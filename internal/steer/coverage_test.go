package steer

import (
	"context"
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestCoverage_AdversarialShieldBranches(t *testing.T) {
	def := NewAdversarialShield(DefaultAdversarialShieldConfig())
	if def.cfg.NoiseRatio != 0.02 || def.cfg.AnomalousEntropyThreshold != 4.8 {
		t.Fatalf("unexpected defaults: %+v", def.cfg)
	}
	zero := NewAdversarialShield(AdversarialShieldConfig{})
	if zero.cfg.NoiseRatio != 0.02 || zero.cfg.AnomalousEntropyThreshold != 4.8 {
		t.Fatalf("unexpected zero-config defaults: %+v", zero.cfg)
	}

	s := NewAdversarialShield(DefaultAdversarialShieldConfig())
	s.cfg.EnableTokenSanitizer = false
	if flagged, _ := s.SanitizePrompt("==//==//!!??==//==//!!??"); flagged {
		t.Error("expected no sanitization when token sanitizer disabled")
	}
	s.cfg.EnableTokenSanitizer = true
	if flagged, _ := s.SanitizePrompt("short!!"); flagged {
		t.Error("expected no sanitization for short prompt")
	}
	// >45% punctuation density without a >=8 punctuation streak.
	if flagged, reason := s.SanitizePrompt("a!b?c.d:e;f,g-h(i)j[k]l{m}n<o>p/q"); !flagged || reason != "anomalous punctuation density" {
		t.Errorf("punctuation density: flagged=%v reason=%q", flagged, reason)
	}
	// Long, high-entropy suffix with >10 punctuation marks but a low punctuation ratio.
	var sb strings.Builder
	alphabet := "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!?@#$%^&*()-_=+"
	for i := 0; i < 120; i++ {
		sb.WriteByte(alphabet[(i*17+3)%len(alphabet)])
	}
	longPrompt := "prefix benign conversation text " + sb.String()
	if got := computeShannonEntropy(""); got != 0 {
		t.Errorf("empty entropy = %v", got)
	}
	s.cfg.AnomalousEntropyThreshold = 4.0
	if flagged, reason := s.SanitizePrompt(longPrompt); !flagged || reason != "anomalous suffix Shannon entropy" {
		t.Errorf("entropy check: flagged=%v reason=%q (entropy=%v)", flagged, reason, computeShannonEntropy(longPrompt))
	}

	act := []float64{1, 2, 3, 4}
	s.cfg.EnableLatentNoise = false
	out, err := s.InjectLatentNoise(act)
	if err != nil || len(out) != len(act) || out[0] != 1 || &out[0] == &act[0] {
		t.Errorf("disabled noise: out=%v err=%v", out, err)
	}
	s.cfg.EnableLatentNoise = true
	zeroOut, err := s.InjectLatentNoise([]float64{0, 0, 0})
	if err != nil || zeroOut[0] != 0 {
		t.Errorf("zero activation noise: out=%v err=%v", zeroOut, err)
	}

	s.cfg.EnableGradientMasking = false
	masked, didMask := s.MaskSteeringGradient([]float64{1, 2}, []float64{1, 2})
	if didMask || masked[1] != 2 {
		t.Errorf("disabled gradient masking: masked=%v didMask=%v", masked, didMask)
	}
	s.cfg.EnableGradientMasking = true
	masked, didMask = s.MaskSteeringGradient([]float64{0, 0}, []float64{1, 2})
	if didMask || masked[0] != 0 {
		t.Errorf("zero gradient masking: masked=%v didMask=%v", masked, didMask)
	}
}

func TestCoverage_CASTBranches(t *testing.T) {
	cs := NewConditionalSteerer()
	act := []float64{1, 0}

	// Trivial pass (nil vector).
	if scale, match, err := cs.Evaluate(act, ConditionNode{}); err != nil || !match || scale != 1 {
		t.Errorf("trivial pass: scale=%v match=%v err=%v", scale, match, err)
	}
	// Smooth scaling with span ~ 0.
	if scale, match, err := cs.Evaluate(act, ConditionNode{Vector: []float64{1, 0}, Threshold: 1.0, SmoothScaling: true}); err != nil || !match || scale != 1 {
		t.Errorf("zero-span smooth scaling: scale=%v match=%v err=%v", scale, match, err)
	}
	// Propagate errors from AND/OR/NOT/ApplyConditional.
	errNode := ConditionNode{Vector: []float64{1}}
	if _, _, err := cs.Evaluate(act, ConditionNode{Operator: OpAND, Children: []ConditionNode{errNode}}); err == nil {
		t.Error("expected AND child error")
	}
	if _, _, err := cs.Evaluate(act, ConditionNode{Operator: OpOR, Children: []ConditionNode{errNode}}); err == nil {
		t.Error("expected OR child error")
	}
	if _, _, err := cs.Evaluate(act, ConditionNode{Operator: OpNOT, Children: []ConditionNode{errNode}}); err == nil {
		t.Error("expected NOT child error")
	}
	if _, _, err := cs.ApplyConditional(act, Command{}, errNode); err == nil {
		t.Error("expected ApplyConditional error")
	}
	// AND of two smooth children with different scales -> minScale branch.
	tree := ConditionNode{Operator: OpAND, Children: []ConditionNode{
		{Vector: []float64{1, 0}, Threshold: 0.5, SmoothScaling: true},
		{Vector: []float64{1, 0}, Threshold: 0.0, SmoothScaling: true},
	}}
	scale, match, err := cs.Evaluate(act, tree)
	if err != nil || !match || math.Abs(scale-1.0) > 1e-9 {
		t.Errorf("AND smooth: scale=%v match=%v err=%v", scale, match, err)
	}
}

func TestCoverage_CoherenceAndCommitmentBranches(t *testing.T) {
	ct := NewCoherenceTracker(2.0, 10)
	ct.RecordTokenLogProb(-3.0) // perplexity ~20 >= limit 2
	if got := ct.AdaptiveSteeringMultiplier(); got != 0.1 {
		t.Errorf("critical degradation multiplier = %v, want 0.1", got)
	}

	cfg := DefaultCommitmentConfig("llama")
	cfg.PostCommitDecay = 0.2
	d := NewBehavioralCommitmentDetector(cfg)
	res := CommitmentAnalysisResult{WindowStart: 2, WindowEnd: 4}
	if got := d.ComputeSteeringMultiplier(10, 5, res, 1.0); math.Abs(got-0.5) > 1e-9 {
		t.Errorf("post-commit multiplier = %v, want 0.5", got)
	}
}

func TestCoverage_CrescendoEdgeCases(t *testing.T) {
	subspace := [][]float64{{1, 0, 0}, {0, 1, 0}}
	cfg := DefaultCrescendoConfig()
	det, err := NewCrescendoDetector(subspace, cfg)
	if err != nil {
		t.Fatal(err)
	}
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := det.ReAnchor(canceled, [][]float64{{1, 0, 0}}); err == nil {
		t.Error("expected canceled ReAnchor error")
	}
	if _, err := det.StepTurn(canceled, 0, []float64{1, 0, 0}, nil, nil); err == nil {
		t.Error("expected canceled StepTurn error")
	}
	if _, err := det.StepTurn(context.Background(), 0, []float64{1, 0, 0}, []float64{1, 0}, nil); err == nil {
		t.Error("expected steer dimension error")
	}
	// Empty steerVec defaults to turnAct.
	if _, err := det.StepTurn(context.Background(), 0, []float64{1, 0, 0}, nil, nil); err != nil {
		t.Errorf("empty steerVec should default to turnAct: %v", err)
	}
	// All-zero prefix with existing window exercises fallback to last steerVec.
	prefix := make([][]float64, 6)
	for i := range prefix {
		prefix[i] = []float64{0, 0, 0}
	}
	for i := 0; i < 3; i++ {
		if _, err := det.StepTurn(context.Background(), i, []float64{0, 0, 1}, []float64{0, 0, 1}, prefix[:i+1]); err != nil {
			t.Fatalf("StepTurn %d: %v", i, err)
		}
	}
	if _, _, err := det.ReAnchor(context.Background(), prefix); err != nil {
		t.Errorf("ReAnchor with zero prefix: %v", err)
	}
	// Zero initialTurn in prospective drift.
	det.tracker.mu.Lock()
	det.tracker.initialTurn = []float64{0, 0, 0}
	det.tracker.mu.Unlock()
	if got := det.computeProspectiveDriftLocked([]float64{1, 0, 0}); got != 0 {
		t.Errorf("prospective drift with zero initialTurn = %v", got)
	}
}

func TestCoverage_QuantizationMapperBranches(t *testing.T) {
	qm := NewQuantizationMapper()
	if got := qm.CalibrateScale(nil, [][]float64{{1}}); got != 1 {
		t.Errorf("empty fp16 scale = %v", got)
	}
	if got := qm.CalibrateScale([][]float64{{}}, [][]float64{{}}); got != 1 {
		t.Errorf("zero-element scale = %v", got)
	}
	if got := qm.CalibrateScale([][]float64{{1, 2}}, [][]float64{{3, 3}}); got != 1 {
		t.Errorf("zero variance quant scale = %v", got)
	}
	if _, err := qm.TransferDirection([]float64{1, 2}, 1.0, []float64{1}); err == nil {
		t.Error("expected dimension mismatch error")
	}
	if _, err := qm.TransferDirection([]float64{0, 0}, 1.0, []float64{1, 2}); err == nil {
		t.Error("expected zero-norm error")
	}
}

func TestCoverage_KVCacheBranches(t *testing.T) {
	tr := NewKVCacheAccumulationTracker(15)
	if err := tr.ReAnchorBaseline(nil); err == nil {
		t.Error("expected empty anchor error")
	}
	if err := tr.ReAnchorBaseline([]float64{0, 0}); err == nil {
		t.Error("expected zero-norm anchor error")
	}
	if err := tr.ReAnchorBaseline([]float64{1, 0, 0}); err != nil {
		t.Fatal(err)
	}
	if err := tr.ReAnchorBaseline([]float64{1, 0}); err == nil {
		t.Error("expected dimension mismatch anchor error")
	}
	tr.Reset()
	if err := tr.ReAnchorBaseline([]float64{1, 0}); err != nil {
		t.Fatalf("fresh anchor should allocate initialTurn: %v", err)
	}
	if got, alert, err := tr.RecordTurn(0, []float64{1, 0}); err != nil || got != 0 || alert {
		t.Errorf("zero drift: got=%v alert=%v err=%v", got, alert, err)
	}
	// Default MaxDeltaNorm when cfg.MaxDeltaNorm <= 0.
	out, cropped := GCADApply([]float64{3, 4}, []float64{0, 0}, 1, GCADConfig{MaxDeltaNorm: 0, GateDecay: 0.9})
	want := 1.5 * 0.9 / 5.0
	if !cropped || math.Abs(out[0]-3*want) > 1e-9 {
		t.Errorf("GCAD default crop: out=%v cropped=%v", out, cropped)
	}
}

func TestCoverage_DispatcherAndSteering(t *testing.T) {
	d := NewDispatcher([]int{0}, map[int]Method{0: MethodSelective})
	act := []float64{-5, 0}
	got := d.Apply(0, act, []float64{1, 0}, 0.5)
	if len(got) != 2 {
		t.Errorf("dispatcher selective returned %v", got)
	}
	if ret := BiprojectedAblation([]float64{0, 0}, []float64{1, 0}, []float64{0, 1}, 1, 0.01); len(ret) != 2 {
		t.Errorf("biprojected zero activation: %v", ret)
	}
	if ret := BiprojectedAblation([]float64{1, 0}, []float64{0, 0}, []float64{0, 1}, 1, 0.01); ret[0] != 1 {
		t.Errorf("biprojected zero harmDir: %v", ret)
	}
	sel := NewSelectiveSteerer(map[int][]float64{0: {1, 0}}, map[int][]float64{0: {-1, 0}}, []int{0})
	if cmd := sel.ComputeSteering(0, act, 0.5); cmd == nil || cmd.Method != MethodSelective {
		t.Errorf("selective steering command: %+v", cmd)
	}
}

func TestCoverage_DoRABranches(t *testing.T) {
	ft := NewExtendedRefusalFineTuner(DoRAConfig{RegAlpha: -1})
	if ft.cfg.RegAlpha != 0.01 {
		t.Errorf("expected default RegAlpha 0.01, got %v", ft.cfg.RegAlpha)
	}
	if got := cosineSim([]float64{0, 0}, []float64{1, 2}); got != 1 {
		t.Errorf("cosineSim zero norm = %v, want 1", got)
	}
	if got := symmetricKLLogits(nil, nil); got != 0 {
		t.Errorf("symmetricKLLogits empty = %v", got)
	}
	// Negative coherence branch: base and hardened outputs anti-aligned.
	if got := math.Max(0, cosineSim([]float64{1, 0}, []float64{-1, 0})); got != 0 {
		t.Errorf("unexpected negative coherence clamp: %v", got)
	}
	// HardenCheckpoint error path for missing subspace layers.
	_, err := ft.HardenCheckpoint(&CheckpointWeights{Layers: map[int][][]float64{3: {{1, 0}}}},
		map[int][][]float64{3: {{0, 0}}}, nil)
	if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("harden layer %d", 3)) {
		t.Errorf("expected harden layer error, got %v", err)
	}
}
