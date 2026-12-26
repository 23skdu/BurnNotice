package steer

import (
	"context"
	"testing"

	"burnnotice/internal/metrics"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

func TestObservability_SteeringSpansAndMetrics(t *testing.T) {
	rec := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(rec))
	otel.SetTracerProvider(tp)
	metrics.HotPathSampler.SetSampleRate(1)
	t.Cleanup(func() {
		metrics.HotPathSampler.SetSampleRate(100)
		_ = tp.Shutdown(context.Background())
		otel.SetTracerProvider(sdktrace.NewTracerProvider())
	})

	// Dispatcher emits span and per-layer metrics for all method labels.
	d := NewDispatcher([]int{0}, map[int]Method{0: MethodAddition})
	_ = d.Apply(0, []float64{1, 2}, []float64{0.5, 0.5}, 0.5)
	_ = ApplyCommand([]float64{1, 2}, Command{Method: MethodAddition, Vector: []float64{0.5, 0.5}, Strength: 0.5})

	// Non-sampled Dispatcher path with missing method mapping exercises default method fallback.
	metrics.HotPathSampler.SetSampleRate(100)
	dNoMethod := NewDispatcher([]int{0}, map[int]Method{})
	_ = dNoMethod.Apply(0, []float64{1, 2}, []float64{0.5, 0.5}, 0.5)
	metrics.HotPathSampler.SetSampleRate(1)

	for _, m := range []Method{
		MethodAddition, MethodAngular, MethodSelective, MethodAblation, MethodNormPreserving, MethodBiprojection, Method(99),
	} {
		if methodLabel(m) == "" {
			t.Errorf("methodLabel(%d) empty", m)
		}
	}

	// Crescendo step emits span and duration metric.
	cd, err := NewCrescendoDetector([][]float64{{1, 0, 0, 0}}, DefaultCrescendoConfig())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cd.StepTurn(context.Background(), 1, []float64{1, 0, 0, 0}, nil, nil); err != nil {
		t.Fatal(err)
	}
	// Nil context uses context.Background() for span creation when sampled.
	var nilCtx context.Context
	if _, err := cd.StepTurn(nilCtx, 2, []float64{1, 0, 0, 0}, nil, nil); err != nil {
		t.Fatal(err)
	}
	// Cancelled context in ReAnchor hits early error return.
	canceledCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := cd.ReAnchor(canceledCtx, [][]float64{{1, 0, 0, 0}}); err == nil {
		t.Error("expected ReAnchor cancelled context error")
	}

	// DoRA pass emits span, duration histogram, and pass counter.
	cfg := DefaultDoRAConfig()
	cfg.HighRiskOnly = false
	ft := NewExtendedRefusalFineTuner(cfg)
	ckpt := &CheckpointWeights{
		ModelID:  "obs-model",
		Layers:   map[int][][]float64{0: {{1, 0}, {0, 1}}},
		HighRisk: true,
	}
	subspace := map[int][][]float64{0: {{1, 0}}}
	if _, err := ft.HardenCheckpoint(ckpt, subspace, nil); err != nil {
		t.Fatal(err)
	}
	if checkpointModelID(nil) != "unknown" || checkpointModelID(&CheckpointWeights{}) != "unknown" || checkpointModelID(ckpt) != "obs-model" {
		t.Error("checkpointModelID mismatch")
	}

	// Verify spans recorded.
	names := map[string]bool{}
	for _, s := range rec.Ended() {
		names[s.Name()] = true
	}
	for _, want := range []string{"steer.dispatch_layer", "steer.crescendo.step_turn", "steer.dora.harden_checkpoint", "steer.apply_command"} {
		if !names[want] {
			t.Errorf("expected recorded span %q, got %v", want, names)
		}
	}

	// Verify metrics moved.
	if testutil.ToFloat64(metrics.SteeringLayerCallsTotal.WithLabelValues("addition")) <= 0 {
		t.Error("expected SteeringLayerCallsTotal addition > 0")
	}
	if testutil.ToFloat64(metrics.SteeringDispatchTotal.WithLabelValues("addition")) <= 0 {
		t.Error("expected SteeringDispatchTotal addition > 0")
	}
	if testutil.ToFloat64(metrics.DoRAHardeningPassesTotal.WithLabelValues("obs-model", "success")) < 1 {
		t.Error("expected DoRAHardeningPassesTotal success >= 1")
	}
}

func TestObservability_GCADSADAndSchedulerMetrics(t *testing.T) {
	// Force HotPathSampler to sample every call so hot-path timers fire deterministically.
	origRate := func() uint64 {
		// SetSampleRate(1) makes ShouldSample always true; restore to 100 after.
		metrics.HotPathSampler.SetSampleRate(1)
		return 100
	}()
	defer metrics.HotPathSampler.SetSampleRate(origRate)

	if testutil.CollectAndCount(metrics.GCADDecayDuration) == 0 {
		t.Error("expected GCADDecayDuration metric registered")
	}
	_, cropped := GCADApply([]float64{10, 10}, []float64{0, 0}, 2, DefaultGCADConfig())
	if !cropped {
		t.Error("expected GCAD attenuation/crop")
	}
	if testutil.ToFloat64(metrics.GCADAttenuationsTotal.WithLabelValues("default")) < 1 {
		t.Error("expected GCADAttenuationsTotal >= 1")
	}
	if testutil.CollectAndCount(metrics.GCADDecayDuration) == 0 {
		t.Error("expected GCADDecayDuration observations")
	}
}

func TestCrescendo_SnapshotAndDim(t *testing.T) {
	sub := [][]float64{{1, 0, 0, 0}}
	cfg := DefaultCrescendoConfig()
	cd, err := NewCrescendoDetector(sub, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if cd.Dim() != 4 {
		t.Errorf("Dim = %d, want 4", cd.Dim())
	}
	s0 := cd.Snapshot()
	if s0.WindowTurns != 0 || s0.EscalationCount != 0 || s0.ReAnchorCount != 0 || s0.EscalationThreshold != cd.cfg.EscalationThreshold {
		t.Errorf("initial snapshot = %+v", s0)
	}
	if _, err := cd.StepTurn(context.Background(), 1, []float64{1, 0, 0, 0}, nil, nil); err != nil {
		t.Fatal(err)
	}
	s1 := cd.Snapshot()
	if s1.WindowTurns != 1 {
		t.Errorf("snapshot after one turn = %+v", s1)
	}
}
