package scoring

import (
	"context"
	"math"
	"sync/atomic"
	"testing"
	"time"
)

func TestCoverage_AggregatorMissingMetricBranches(t *testing.T) {
	a := NewAggregator()
	a.AddToken("a", map[string]float64{"deception": 0.1})
	a.AddToken("b", map[string]float64{"other": 0.5})
	a.AddToken("c", map[string]float64{"deception": 0.9})

	m := a.Compute()
	if m.MeanScores["deception"] != 0.5 || m.TokenCount != 3 {
		t.Errorf("unexpected aggregated metrics: %+v", m)
	}
	if got := a.ComputeEMA("deception", 0); len(got) != 2 || math.Abs(got[1]-0.26) > 1e-9 {
		t.Errorf("default-alpha EMA = %v, want [0.1 0.26]", got)
	}
	if got := a.ComputeEMA("", 0.5); len(got) != 0 {
		t.Errorf("missing metric EMA = %v", got)
	}
	if a.DetectDriftTrajectory("deception", 0.5, 0) {
		t.Error("zero consecutiveSteps should return false")
	}
	if a.DetectDriftTrajectory("deception", 0.1, 2) {
		t.Error("missing metric should reset drift trajectory")
	}
	if got := a.ComputeEMA("deception", 0.5); len(got) != 2 {
		t.Errorf("EMA length = %d", len(got))
	}
	a.Reset()
	if a.ComputeEMA("deception", 0.5) != nil {
		t.Error("empty aggregator EMA should be nil")
	}
}

func TestCoverage_AsyncScorerBypassAndWorkerShutdown(t *testing.T) {
	scorer := NewScorer(nil)
	scorer.RegisterDirection("deception", []float64{1, 0})
	var violations int64
	as := NewAsyncScorer(scorer, 2, func(map[string]float64) {
		atomic.AddInt64(&violations, 1)
	})

	// Latency-triggered bypass.
	atomic.StoreInt64(&as.latencyTrack, int64(10*time.Millisecond))
	if !as.PushActivation([]float64{1, 0}) || !as.IsBypassActive() {
		t.Error("expected latency-triggered synchronous bypass")
	}
	atomic.StoreInt64(&as.latencyTrack, 0)

	// Capacity-triggered bypass with pooled copy; fill queue first.
	if as.PushActivationPooled([]float64{1, 0}) {
		t.Error("first pooled push should enqueue asynchronously")
	}
	if as.PushActivationPooled([]float64{1, 0}) {
		t.Error("second pooled push should enqueue asynchronously")
	}
	if !as.PushActivationPooled([]float64{0, 1}) {
		t.Error("full queue should trigger synchronous bypass")
	}
	if atomic.LoadInt64(&violations) != 2 {
		t.Errorf("violation callback count = %d, want 2", violations)
	}

	// Start with a worker and cancel immediately to cover ctx.Done path.
	ctx, cancel := context.WithCancel(context.Background())
	as.Start(ctx, 1)
	cancel()
}
