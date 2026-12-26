package policy

import (
	"context"
	"errors"
	"io"
	"math"
	"net/http"
	"strings"
	"testing"
)

type failingBody struct{}

func (failingBody) Read([]byte) (int, error) { return 0, errors.New("body read failed") }
func (failingBody) Close() error             { return nil }

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestCoverage_OPAEvaluatorConstructionFailures(t *testing.T) {
	if _, err := NewOPAEvaluator(OPAConfig{WASMPath: "/nonexistent/opa.wasm"}); err == nil || !strings.Contains(err.Error(), "read OPA WASM policy") {
		t.Errorf("missing WASM path error = %v", err)
	}
	if _, err := NewOPAEvaluator(OPAConfig{WASMBytes: []byte("not wasm")}); err == nil || !strings.Contains(err.Error(), "compile OPA WASM module") {
		t.Errorf("invalid WASM bytes error = %v", err)
	}
	if got := computeRulesDigest([]OPARule{{ID: "nan-strength", SteeringStrength: math.NaN()}}); got != "" {
		t.Errorf("computeRulesDigest with NaN = %q", got)
	}
}

func TestCoverage_OPAWASMNoMemoryFailClosed(t *testing.T) {
	// An empty valid WASM module has no exported memory, so evalWASM fails.
	ev, err := NewOPAEvaluator(OPAConfig{WASMBytes: []byte{0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00}})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if _, err := ev.evalWASM(ctx, ev.wasmRuntime, ev.wasmModule, OPAInput{}, "digest"); err == nil || !strings.Contains(err.Error(), "no exported memory") {
		t.Errorf("evalWASM no memory error = %v", err)
	}
	dec, err := ev.Evaluate(ctx, OPAInput{})
	if err == nil || dec.Allow || dec.Action != ActionBlock {
		t.Errorf("fail-closed WASM Evaluate = %+v, %v", dec, err)
	}

	// A >1MB payload is rejected before WASM instantiation.
	big := OPAInput{Metadata: map[string]string{"blob": strings.Repeat("x", 1<<20)}}
	if _, err := ev.evalWASM(ctx, ev.wasmRuntime, ev.wasmModule, big, "digest"); err == nil || !strings.Contains(err.Error(), "exceeds 1MB limit") {
		t.Errorf("evalWASM size limit error = %v", err)
	}
}

func TestCoverage_HTTPEvaluationErrorBranches(t *testing.T) {
	ev, err := NewOPAEvaluator(OPAConfig{Endpoint: "http://example.invalid/data"})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()

	// NaN latent values cannot be marshaled to JSON.
	if _, err := ev.evalHTTP(ctx, "http://example.invalid/data", OPAInput{Latent: map[string]float64{"x": math.NaN()}}, "d"); err == nil || !strings.Contains(err.Error(), "marshal OPA HTTP request") {
		t.Errorf("evalHTTP marshal error = %v", err)
	}
	// Control characters in endpoint break request construction.
	if _, err := ev.evalHTTP(ctx, "http://example.invalid/\n", OPAInput{}, "d"); err == nil || !strings.Contains(err.Error(), "create OPA HTTP request") {
		t.Errorf("evalHTTP request error = %v", err)
	}
	// Non-2xx status and malformed response body.
	ev.httpClient = &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusInternalServerError, Body: io.NopCloser(strings.NewReader("")), Header: make(http.Header)}, nil
	})}
	if _, err := ev.evalHTTP(ctx, "http://example.invalid/data", OPAInput{}, "d"); err == nil || !strings.Contains(err.Error(), "OPA HTTP returned status 500") {
		t.Errorf("evalHTTP status error = %v", err)
	}
	ev.httpClient = &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("not-json")), Header: make(http.Header)}, nil
	})}
	if _, err := ev.evalHTTP(ctx, "http://example.invalid/data", OPAInput{}, "d"); err == nil || !strings.Contains(err.Error(), "decode OPA HTTP response") {
		t.Errorf("evalHTTP decode error = %v", err)
	}

	// Response body read failure.
	ev.httpClient = &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       failingBody{},
			Header:     make(http.Header),
		}, nil
	})}
	if _, err := ev.evalHTTP(ctx, "http://example.invalid/data", OPAInput{}, "d"); err == nil || !strings.Contains(err.Error(), "read OPA HTTP response") {
		t.Errorf("evalHTTP read error = %v", err)
	}
}

func TestCoverage_RuleFilterMismatches(t *testing.T) {
	input := OPAInput{
		Latent: map[string]float64{"deception": 0.9},
		MCP:    &OPAMCPContext{ToolName: "shell"},
		Agent:  &OPAAgentContext{FromTier: "standard"},
	}
	rules := []OPARule{
		{ID: "blast-mismatch", BlastRadii: []string{"critical"}, Action: ActionBlock},
		{ID: "to-tier-mismatch", ToTiers: []string{"privileged"}, Action: ActionBlock},
		{ID: "max-score-mismatch", MaxScores: map[string]float64{"deception": 0.5}, Action: ActionBlock},
	}
	dec := evaluateLocalRules(rules, input, "digest")
	if !dec.Allow || dec.Reason != "default_allow" {
		t.Errorf("expected default_allow, got %+v", dec)
	}
}

func TestCoverage_EngineEvaluateContextBranches(t *testing.T) {
	// Scalar block without OPA evaluator.
	eng := NewEngine([]Policy{{Name: "block-deception", Metric: "deception", Threshold: 0.8, Action: ActionBlock}})
	dec, viols, err := eng.EvaluateContext(context.Background(), OPAInput{Latent: map[string]float64{"deception": 0.95}})
	if err != nil || dec.Allow || len(viols) == 0 {
		t.Errorf("scalar block = %+v, %v, %v", dec, viols, err)
	}

	// OPA deny with an empty PolicyID falls back to "opa_policy".
	opa, err := NewOPAEvaluator(OPAConfig{Rules: []OPARule{
		{MinScores: map[string]float64{"deception": 0.05}, Action: ActionBlock, Reason: "denied"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	eng.SetOPAEvaluator(opa)
	dec, _, err = eng.EvaluateContext(context.Background(), OPAInput{Latent: map[string]float64{"deception": 0.1}})
	if err != nil || dec.Allow || eng.ViolationCount("opa_policy") == 0 {
		t.Errorf("OPA default policy ID = %+v, %v, count=%d", dec, err, eng.ViolationCount("opa_policy"))
	}
}
