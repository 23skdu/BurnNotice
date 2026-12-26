//go:build cgo

package engine

import (
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/yalue/onnxruntime_go"
)

func TestRetry_ORTEnvInitTransientRecovery(t *testing.T) {
	origInit, origLib := ortInitializeEnv, ortSetLibPath
	origSleep, origIsInit := ortBackoffSleep, ortIsInitialized
	origErr := onnxEnvErr
	t.Cleanup(func() {
		ortInitializeEnv, ortSetLibPath = origInit, origLib
		ortBackoffSleep, ortIsInitialized = origSleep, origIsInit
		onnxEnvInit = sync.Once{}
		onnxEnvErr = origErr
	})

	onnxEnvInit = sync.Once{}
	onnxEnvErr = nil
	ortIsInitialized = func() bool { return false }
	var libPath string
	ortSetLibPath = func(p string) { libPath = p }
	t.Setenv("ONNX_RUNTIME_LIB", "/custom/libonnxruntime.so")

	calls := 0
	var backoffs []time.Duration
	ortInitializeEnv = func(...onnxruntime_go.EnvironmentOption) error {
		calls++
		if calls < 3 {
			return errors.New("transient shared library lock")
		}
		return nil
	}
	ortBackoffSleep = func(d time.Duration) { backoffs = append(backoffs, d) }

	// Use newORTSession to cover the sync.Once wrapper; session creation after env success
	// may fail on nonexistent file, which is expected and non-errORTUnavailable.
	_, err := newORTSession("/nonexistent/model.onnx", []string{"input_ids"}, []string{"hidden_states"})
	if err != nil && errors.Is(err, errORTUnavailable) {
		t.Fatalf("expected env init recovery, got errORTUnavailable")
	}
	if calls != 3 || libPath != "/custom/libonnxruntime.so" {
		t.Errorf("init calls=%d libPath=%q", calls, libPath)
	}
	if len(backoffs) != 2 || backoffs[0] != 50*time.Millisecond || backoffs[1] != 100*time.Millisecond {
		t.Errorf("backoffs = %v, want [50ms 100ms]", backoffs)
	}
	if onnxEnvErr != nil {
		t.Errorf("expected nil onnxEnvErr after recovery, got %v", onnxEnvErr)
	}
}

func TestRetry_ORTEnvInitExhaustionAndAlreadyInitialized(t *testing.T) {
	origInit := ortInitializeEnv
	origSleep, origIsInit := ortBackoffSleep, ortIsInitialized
	origErr := onnxEnvErr
	t.Cleanup(func() {
		ortInitializeEnv = origInit
		ortBackoffSleep, ortIsInitialized = origSleep, origIsInit
		onnxEnvInit = sync.Once{}
		onnxEnvErr = origErr
	})

	t.Setenv("ONNX_RUNTIME_LIB", "")
	ortIsInitialized = func() bool { return false }
	ortBackoffSleep = func(time.Duration) {}
	calls := 0
	ortInitializeEnv = func(...onnxruntime_go.EnvironmentOption) error { calls++; return errors.New("persistent ORT failure") }
	initORTEnvironmentWithRetry()
	if calls != maxORTInitAttempts || onnxEnvErr == nil {
		t.Errorf("exhaustion calls=%d onnxEnvErr=%v", calls, onnxEnvErr)
	}

	// Already initialized skips InitializeEnvironment.
	ortIsInitialized = func() bool { return true }
	calls = 0
	initORTEnvironmentWithRetry()
	if calls != 0 {
		t.Errorf("already-initialized should skip init, calls=%d", calls)
	}
}
