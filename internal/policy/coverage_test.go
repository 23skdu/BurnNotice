package policy

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestNormalizeDecision_AllBranches(t *testing.T) {
	cases := []struct {
		dec  OPADecision
		want OPADecision
	}{
		{OPADecision{Allow: true}, OPADecision{Allow: true, Action: ActionAllow}},
		{OPADecision{Allow: false}, OPADecision{Allow: false, Action: ActionBlock}},
		{OPADecision{Allow: true, Action: ActionLog}, OPADecision{Allow: true, Action: ActionLog}},
		{OPADecision{Allow: false, Action: ActionTerminate}, OPADecision{Allow: false, Action: ActionTerminate}},
		{OPADecision{Allow: true, Action: ActionSteer}, OPADecision{Allow: true, Action: ActionSteer}},
		{OPADecision{Allow: false, Action: ActionBlock}, OPADecision{Allow: false, Action: ActionBlock}},
	}
	for _, tc := range cases {
		dec := tc.dec
		normalizeDecision(&dec)
		if dec.Allow != tc.want.Allow || dec.Action != tc.want.Action {
			t.Errorf("normalizeDecision(%+v) = %+v, want %+v", tc.dec, dec, tc.want)
		}
	}
}

func TestEvalHTTP_ErrorPaths(t *testing.T) {
	// Test with a server that returns non-200
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer server.Close()

	e, _ := NewOPAEvaluator(OPAConfig{Endpoint: server.URL})
	dec, err := e.evalHTTP(context.Background(), server.URL, OPAInput{}, "digest")
	if err == nil {
		t.Errorf("expected error, got dec=%+v", dec)
	}

	// Test with invalid JSON response
	server2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("not json"))
	}))
	defer server2.Close()

	e2, _ := NewOPAEvaluator(OPAConfig{Endpoint: server2.URL})
	_, err = e2.evalHTTP(context.Background(), server2.URL, OPAInput{}, "digest")
	if err == nil {
		t.Error("expected error for invalid JSON")
	}

	// Test with null result
	server3 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"result": null}`))
	}))
	defer server3.Close()

	e3, _ := NewOPAEvaluator(OPAConfig{Endpoint: server3.URL})
	dec3, err := e3.evalHTTP(context.Background(), server3.URL, OPAInput{}, "digest")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !dec3.Allow {
		t.Error("expected allow for null result")
	}

	// Test with boolean result true
	server4 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"result": true}`))
	}))
	defer server4.Close()

	e4, _ := NewOPAEvaluator(OPAConfig{Endpoint: server4.URL})
	dec4, err := e4.evalHTTP(context.Background(), server4.URL, OPAInput{}, "digest")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !dec4.Allow {
		t.Error("expected allow for true result")
	}

	// Test with boolean result false
	server5 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"result": false}`))
	}))
	defer server5.Close()

	e5, _ := NewOPAEvaluator(OPAConfig{Endpoint: server5.URL})
	dec5, err := e5.evalHTTP(context.Background(), server5.URL, OPAInput{}, "digest")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec5.Allow {
		t.Error("expected deny for false result")
	}

	// Test with structured result
	server6 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"result": {"allow": false, "action": "block", "reason": "denied"}}`))
	}))
	defer server6.Close()

	e6, _ := NewOPAEvaluator(OPAConfig{Endpoint: server6.URL})
	dec6, err := e6.evalHTTP(context.Background(), server6.URL, OPAInput{}, "digest")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec6.Allow {
		t.Error("expected deny for structured result")
	}
	if dec6.Reason != "denied" {
		t.Errorf("reason = %q, want denied", dec6.Reason)
	}

	// Test with invalid structured result
	server7 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"result": {"allow": "not-a-bool"}}`))
	}))
	defer server7.Close()

	e7, _ := NewOPAEvaluator(OPAConfig{Endpoint: server7.URL})
	_, err = e7.evalHTTP(context.Background(), server7.URL, OPAInput{}, "digest")
	if err == nil {
		t.Error("expected error for invalid structured result")
	}
}
