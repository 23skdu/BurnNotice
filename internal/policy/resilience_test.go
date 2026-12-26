package policy

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"burnnotice/internal/resilience"
)

func TestOPASidecarRetryAndGracefulFallback(t *testing.T) {
	// Transient 503 on first call then healthy response -> retry recovers without fallback.
	var okHits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if okHits.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		_, _ = w.Write([]byte(`{"result": false}`))
	}))
	defer srv.Close()

	ev, err := NewOPAEvaluator(OPAConfig{
		Endpoint:     srv.URL,
		MaxRetries:   2,
		RetryBackoff: time.Millisecond,
		Rules: []OPARule{
			{ID: "local-fallback", MinScores: map[string]float64{"deception": 0.5}, Action: ActionBlock},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	dec, err := ev.Evaluate(context.Background(), OPAInput{Latent: map[string]float64{"deception": 0.9}})
	if err != nil || dec.Allow || dec.Reason != "opa_http_deny" {
		t.Errorf("expected retried sidecar deny, got %+v err=%v", dec, err)
	}
	if ev.CircuitState() != resilience.StateClosed {
		t.Errorf("expected closed breaker after success, got %v", ev.CircuitState())
	}

	// Non-retryable 400 is not retried.
	var badHits atomic.Int32
	srv400 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		badHits.Add(1)
		w.WriteHeader(http.StatusBadRequest)
	}))
	defer srv400.Close()
	ev400, _ := NewOPAEvaluator(OPAConfig{Endpoint: srv400.URL, MaxRetries: 5, RetryBackoff: time.Millisecond, Rules: []OPARule{
		{ID: "local-rule", MinScores: map[string]float64{"deception": 0.1}, Action: ActionSteer},
	}})
	// Graceful degradation to local rule on sidecar failure.
	decLocal, err := ev400.Evaluate(context.Background(), OPAInput{Latent: map[string]float64{"deception": 0.8}})
	if err != nil || decLocal.PolicyID != "local-rule" {
		t.Errorf("expected local rule fallback on 400, got %+v err=%v", decLocal, err)
	}
	if badHits.Load() != 1 {
		t.Errorf("non-retryable 400 hit count = %d, want 1", badHits.Load())
	}

	// Circuit breaker opens after repeated failures -> falls back to local rules without HTTP hits.
	var failHits atomic.Int32
	srvDown := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		failHits.Add(1)
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer srvDown.Close()
	br := resilience.NewCircuitBreaker(2, time.Hour)
	evDown, _ := NewOPAEvaluator(OPAConfig{
		Endpoint:     srvDown.URL,
		MaxRetries:   1,
		RetryBackoff: time.Millisecond,
		Breaker:      br,
		Rules: []OPARule{
			{ID: "fallback-rule", MinScores: map[string]float64{"deception": 0.05}, Action: ActionBlock},
		},
	})
	for i := 0; i < 2; i++ {
		d, err := evDown.Evaluate(context.Background(), OPAInput{Latent: map[string]float64{"deception": 0.8}})
		if err != nil || d.PolicyID != "fallback-rule" {
			t.Fatalf("fallback evaluation %d failed: %+v %v", i, d, err)
		}
	}
	if evDown.CircuitState() != resilience.StateOpen {
		t.Fatalf("expected circuit open after repeated failures, got %v", evDown.CircuitState())
	}
	beforeHits := failHits.Load()
	dCircuit, err := evDown.Evaluate(context.Background(), OPAInput{Latent: map[string]float64{"deception": 0.8}})
	if err != nil || dCircuit.PolicyID != "fallback-rule" || failHits.Load() != beforeHits {
		t.Errorf("open circuit should skip HTTP and use fallback: %+v err=%v hits=%d", dCircuit, err, failHits.Load())
	}

	// FailOpen with no local rules -> allow on sidecar failure / open circuit.
	evFO, _ := NewOPAEvaluator(OPAConfig{Endpoint: srvDown.URL, MaxRetries: 1, RetryBackoff: time.Millisecond, FailOpen: true})
	dFO, err := evFO.Evaluate(context.Background(), OPAInput{})
	if err != nil || !dFO.Allow || dFO.Reason != "opa_http_fail_open" {
		t.Errorf("expected FailOpen allow, got %+v err=%v", dFO, err)
	}

	// No rules and FailOpen=false -> error with opa_http_error reason.
	evBlock, _ := NewOPAEvaluator(OPAConfig{Endpoint: srvDown.URL, MaxRetries: 0, RetryBackoff: time.Millisecond})
	dBlk, err := evBlock.Evaluate(context.Background(), OPAInput{})
	if err == nil || dBlk.Allow || dBlk.Reason == "" {
		t.Errorf("expected fail-closed error, got %+v err=%v", dBlk, err)
	}
}

func TestOPASidecarTransientErrorClassifier(t *testing.T) {
	if !isTransientOPAErr(resilience.New(resilience.CodeTimeout, "", "", "", errors.New("t"))) {
		t.Error("timeout should be retryable")
	}
	if isTransientOPAErr(resilience.New(resilience.CodeValidation, "", "", "", nil)) {
		t.Error("validation should not be retryable")
	}
}

type timeoutRoundTripper struct{}

func (timeoutRoundTripper) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, context.DeadlineExceeded
}

func TestOPASidecarHTTPTimeoutClassification(t *testing.T) {
	client := &http.Client{Transport: timeoutRoundTripper{}}
	ev, err := NewOPAEvaluator(OPAConfig{
		Endpoint:     "http://opa.local/v1/data",
		HTTPClient:   client,
		MaxRetries:   1,
		RetryBackoff: time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = ev.evalHTTP(context.Background(), "http://opa.local/v1/data", OPAInput{}, "d")
	if resilience.CodeOf(err) != resilience.CodeTimeout {
		t.Errorf("evalHTTP timeout code = %v, want %v", resilience.CodeOf(err), resilience.CodeTimeout)
	}
	if _, err := ev.Evaluate(context.Background(), OPAInput{}); err == nil {
		t.Error("expected Evaluate fail-closed error on timeout")
	}
}
