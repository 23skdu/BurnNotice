package resilience

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestErrorFormattingAndCodes(t *testing.T) {
	cause := errors.New("connection refused")
	cases := []*Error{
		New(CodeNetwork, "http.get", "request failed", "check network", cause),
		New(CodeTimeout, "", "deadline", "", cause),
		New(CodeValidation, "flag", "bad flag", "", nil),
		{Code: CodeInternal, Message: "bare"},
	}
	for _, ce := range cases {
		if ce.Error() == "" || ce.Unwrap() != ce.Err {
			t.Errorf("unexpected Error()/Unwrap() on %+v", ce)
		}
	}

	inner := New(CodeRateLimited, "op", "429", "", cause)
	wrappedTyped := errors.Join(errors.New("layer"), inner)
	if CodeOf(wrappedTyped) != CodeRateLimited {
		t.Errorf("CodeOf(wrapped typed) = %v", CodeOf(wrappedTyped))
	}
	if CodeOf(errors.Join(errors.New("x"), context.DeadlineExceeded)) != CodeTimeout {
		t.Error("expected CodeTimeout for deadline exceeded")
	}
	if CodeOf(errors.New("plain")) != CodeInternal {
		t.Error("expected CodeInternal for plain error")
	}
	if CodeOf(nil) != "" {
		t.Error("expected empty code for nil error")
	}

	for status, want := range map[int]Code{
		401: CodeAuth, 403: CodeAuth, 404: CodeNotFound, 429: CodeRateLimited,
		500: CodeUnavailable, 503: CodeUnavailable, 400: CodeValidation, 200: CodeNetwork,
	} {
		if got := CodeForStatus(status); got != want {
			t.Errorf("CodeForStatus(%d) = %v, want %v", status, got, want)
		}
	}
}

func TestBackoffSchedule(t *testing.T) {
	if d := Backoff(0, 100*time.Millisecond); d != 100*time.Millisecond {
		t.Errorf("attempt 0 backoff = %v", d)
	}
	if d := Backoff(2, 100*time.Millisecond); d != 400*time.Millisecond {
		t.Errorf("attempt 2 backoff = %v", d)
	}
	if d := Backoff(0, -1); d != 0 {
		t.Errorf("negative base backoff = %v", d)
	}
	if d := Backoff(2, 0); d != 0 {
		t.Errorf("zero base backoff = %v", d)
	}
	if d := Backoff(100, time.Second); d != maxBackoff {
		t.Errorf("overflow backoff = %v, want cap %v", d, maxBackoff)
	}
}

func TestRetryDo(t *testing.T) {
	// Succeeds on third attempt.
	calls := 0
	err := Do(context.Background(), 4, time.Millisecond, func(err error) bool { return true }, func() error {
		calls++
		if calls < 3 {
			return errors.New("transient")
		}
		return nil
	})
	if err != nil || calls != 3 {
		t.Errorf("expected success after 3 attempts, calls=%d err=%v", calls, err)
	}

	// Non-retryable stops on first error.
	calls = 0
	_ = Do(context.Background(), 4, time.Millisecond, func(error) bool { return false }, func() error {
		calls++
		return errors.New("fatal")
	})
	if calls != 1 {
		t.Errorf("non-retryable attempts = %d, want 1", calls)
	}

	// maxAttempts < 1 clamps to 1; nil retryable retries up to maxAttempts; zero backoff skips sleeping.
	calls = 0
	var nilCtx context.Context
	_ = Do(nilCtx, 0, 0, nil, func() error {
		calls++
		return errors.New("x")
	})
	if calls != 1 {
		t.Errorf("clamped maxAttempts calls = %d", calls)
	}
	calls = 0
	_ = Do(context.Background(), 2, 0, nil, func() error { calls++; return errors.New("zero-backoff") })
	if calls != 2 {
		t.Errorf("zero-backoff attempts = %d, want 2", calls)
	}

	// Exhausts attempts.
	calls = 0
	_ = Do(context.Background(), 2, time.Millisecond, nil, func() error { calls++; return errors.New("always") })
	if calls != 2 {
		t.Errorf("exhausted attempts = %d, want 2", calls)
	}

	// Context cancelled before execution.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := Do(ctx, 3, time.Millisecond, nil, func() error { return errors.New("x") }); !errors.Is(err, context.Canceled) {
		t.Errorf("pre-cancelled ctx error = %v", err)
	}

	// Context cancelled during backoff sleep.
	ctx2, cancel2 := context.WithCancel(context.Background())
	go func() {
		time.Sleep(20 * time.Millisecond)
		cancel2()
	}()
	start := time.Now()
	_ = Do(ctx2, 3, 5*time.Second, nil, func() error { return errors.New("x") })
	if time.Since(start) > time.Second {
		t.Error("backoff did not wake on context cancellation")
	}
}

func TestCircuitBreakerLifecycle(t *testing.T) {
	now := time.Unix(1000, 0)
	cb := NewCircuitBreaker(0, -5)
	cb.now = func() time.Time { return now }

	if !cb.Allow() || cb.State() != StateClosed {
		t.Fatal("initial breaker should be closed and allow")
	}
	cb.RecordFailure()
	if cb.Allow() || cb.State() != StateOpen {
		t.Fatalf("expected open and disallowing after threshold 1, state=%v", cb.State())
	}
	if cb.Allow() {
		t.Fatal("open breaker should reject before resetAfter")
	}

	now = now.Add(31 * time.Second)
	if !cb.Allow() || cb.State() != StateHalfOpen {
		t.Fatalf("expected half_open after timeout, got %v", cb.State())
	}
	if !cb.Allow() {
		t.Fatal("half_open should allow trial calls")
	}
	// Failure in half-open re-opens immediately.
	cb.RecordFailure()
	if cb.State() != StateOpen || cb.Allow() {
		t.Fatal("expected re-open after half-open failure")
	}

	// Close again and verify RecordSuccess resets.
	now = now.Add(31 * time.Second)
	_ = cb.Allow()
	cb.RecordSuccess()
	if cb.State() != StateClosed || !cb.Allow() {
		t.Error("expected closed after RecordSuccess")
	}

	// Threshold 3 allows 2 failures before opening; second half-open success closes.
	cb3 := NewCircuitBreaker(3, time.Second)
	cb3.RecordFailure()
	cb3.RecordFailure()
	if !cb3.Allow() {
		t.Error("should still allow below threshold")
	}
	cb3.RecordFailure()
	if cb3.Allow() {
		t.Error("should open at 3 failures")
	}
}

func TestCircuitBreakerConcurrent(t *testing.T) {
	cb := NewCircuitBreaker(5, 10*time.Millisecond)
	var wg sync.WaitGroup
	var ops atomic.Int32
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				if cb.Allow() {
					ops.Add(1)
				}
				if i%3 == 0 {
					cb.RecordSuccess()
				} else {
					cb.RecordFailure()
				}
				_ = cb.State()
			}
		}()
	}
	wg.Wait()
	if ops.Load() == 0 {
		t.Error("expected some allowed operations")
	}
}
