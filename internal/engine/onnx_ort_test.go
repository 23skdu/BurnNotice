//go:build cgo

package engine

import (
	"errors"
	"strings"
	"sync"
	"testing"
)

type fakeORTValue struct {
	destroyed *int
}

func (f *fakeORTValue) Destroy() error {
	(*f.destroyed)++
	return nil
}
func (f *fakeORTValue) raw() any { return nil }

type fakeORTRunner struct {
	runErr     error
	destroyErr error
	runCalls   int
}

func (r *fakeORTRunner) Run(_, _ []ortTensor) error {
	r.runCalls++
	return r.runErr
}
func (r *fakeORTRunner) Destroy() error { return r.destroyErr }

func TestCoverage_ORTSessionRunAndDestroy(t *testing.T) {
	origIn, origOut := newORTInputTensor, newORTOutputTensor
	defer func() { newORTInputTensor, newORTOutputTensor = origIn, origOut }()

	// Exercise default tensor constructors (they return an error when ORT is unavailable).
	_, _ = origIn([]int64{1}, []int64{1})
	_, _ = origOut([]int64{1}, []float32{1})

	wantErr := errors.New("injected ORT failure")
	newORTInputTensor = func([]int64, []int64) (ortTensor, error) { return nil, wantErr }
	runner := &fakeORTRunner{}
	s := &ortSession{s: runner}
	if err := s.Run([]int64{1}, []int64{1}, []float32{1}, []int64{1}); !errors.Is(err, wantErr) {
		t.Errorf("input tensor error = %v", err)
	}
	if runner.runCalls != 0 {
		t.Error("runner should not be invoked on input tensor error")
	}

	if got := ortValues(nil); len(got) != 0 {
		t.Errorf("ortValues(nil) = %v", got)
	}
	var inDestroyed, outDestroyed int
	newORTInputTensor = func([]int64, []int64) (ortTensor, error) {
		return &fakeORTValue{destroyed: &inDestroyed}, nil
	}
	newORTOutputTensor = func([]int64, []float32) (ortTensor, error) { return nil, wantErr }
	if err := s.Run([]int64{1}, []int64{1}, []float32{1}, []int64{1}); !errors.Is(err, wantErr) {
		t.Errorf("output tensor error = %v", err)
	}
	if inDestroyed != 1 {
		t.Errorf("input tensor destroy count = %d, want 1", inDestroyed)
	}

	newORTOutputTensor = func([]int64, []float32) (ortTensor, error) {
		return &fakeORTValue{destroyed: &outDestroyed}, nil
	}
	runner.runErr = errors.New("run failed")
	if err := s.Run([]int64{1}, []int64{1}, []float32{1}, []int64{1}); err == nil || err.Error() != "run failed" {
		t.Errorf("runner error = %v", err)
	}
	if inDestroyed != 2 || outDestroyed != 1 {
		t.Errorf("destroy counts: in=%d out=%d", inDestroyed, outDestroyed)
	}
	runner.runErr = nil
	if err := s.Run([]int64{1}, []int64{1}, []float32{1}, []int64{1}); err != nil {
		t.Errorf("successful run = %v", err)
	}
	runner.destroyErr = errors.New("destroy failed")
	if err := s.Destroy(); err == nil {
		t.Error("expected destroy error")
	}
}

func TestCoverage_ORTSessionInitAndCreateSessionError(t *testing.T) {
	// Save and reset the package env init state so tests remain order-independent.
	origErr := onnxEnvErr
	defer func() {
		onnxEnvInit = sync.Once{}
		onnxEnvErr = origErr
	}()

	t.Setenv("ONNX_RUNTIME_LIB", "/nonexistent/libonnxruntime.so")
	onnxEnvInit = sync.Once{}
	onnxEnvErr = nil
	_, err := newORTSession("/nonexistent/model.onnx", []string{"input_ids"}, []string{"hidden_states"})
	if !errors.Is(err, errORTUnavailable) {
		t.Fatalf("expected errORTUnavailable, got %v", err)
	}

	// Force the env init to be satisfied with a nil error so createSession
	// receives a non-fallback error from newORTSession (ORT not initialized).
	onnxEnvErr = nil
	e := NewONNXEngine("/nonexistent/model.onnx", ModelConfig{})
	_, err = e.createSession([]string{"hidden_states"})
	if err == nil || errors.Is(err, errORTUnavailable) {
		t.Fatalf("expected native ORT creation error, got %v", err)
	}
	if !strings.Contains(err.Error(), "InitializeRuntime") {
		t.Errorf("unexpected ORT error: %v", err)
	}
	var _ onnxSession = (*ortSession)(nil)
}
