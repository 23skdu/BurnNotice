package resilience

import (
	"context"
	"time"
)

const maxBackoff = 30 * time.Second

// Backoff returns base * 2^attempt capped at 30s (attempt is 0-based retry index).
func Backoff(attempt int, base time.Duration) time.Duration {
	if base <= 0 || attempt <= 0 {
		if attempt <= 0 && base > 0 {
			return base
		}
		return 0
	}
	d := base
	for i := 0; i < attempt; i++ {
		if d >= maxBackoff/2 {
			return maxBackoff
		}
		d *= 2
	}
	return d
}

// Do executes fn with exponential backoff up to maxAttempts total attempts.
// An attempt is retried only if retryable(err) returns true and ctx is not done.
func Do(ctx context.Context, maxAttempts int, baseBackoff time.Duration, retryable func(error) bool, fn func() error) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	for attempt := 0; ; attempt++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		err := fn()
		if err == nil {
			return nil
		}
		if attempt+1 >= maxAttempts || (retryable != nil && !retryable(err)) {
			return err
		}
		d := Backoff(attempt, baseBackoff)
		if d <= 0 {
			continue
		}
		timer := time.NewTimer(d)
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-timer.C:
		}
	}
}
