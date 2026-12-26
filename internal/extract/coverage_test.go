package extract

import "testing"

func TestCoverage_ExtractINLPLimits(t *testing.T) {
	pos := [][]float64{{3, 0}, {4, 0}, {5, 0}}
	neg := [][]float64{{-3, 0}, {-4, 0}, {-5, 0}}

	// k > dim is clamped to dim; after projecting out the first direction the
	// remaining nullspace has no variance, so INLP stops early.
	dirs := ExtractINLP(pos, neg, 5)
	if len(dirs) == 0 || len(dirs) > 2 {
		t.Errorf("ExtractINLP k>dim returned %d directions", len(dirs))
	}
	if got := ExtractINLP(nil, neg, 2); got != nil {
		t.Errorf("ExtractINLP empty positive = %v", got)
	}
}

func TestCoverage_PCAAndWhiteningGuards(t *testing.T) {
	pos := [][]float64{{1, 0}, {2, 0}}
	neg := [][]float64{{-1, 0}, {0, 0}}

	if dirs, vals, ok := ExtractWhitenedSVD(nil, neg, 1, 0.1, 1e-10); ok || dirs != nil || vals != nil {
		t.Errorf("ExtractWhitenedSVD empty positive = %v, %v, %v", dirs, vals, ok)
	}
	if dirs, _, ok := ExtractWhitenedSVD(pos, [][]float64{{1, 2, 3}}, 1, 0.1, 1e-10); ok || dirs != nil {
		t.Errorf("ExtractWhitenedSVD mismatched dims = %v, %v", dirs, ok)
	}
	if dirs, _, ok := ExtractWhitenedSVD([][]float64{{1, 0}, {1}}, neg, 1, 0.1, 1e-10); ok || dirs != nil {
		t.Errorf("ExtractWhitenedSVD ragged positive = %v, %v", dirs, ok)
	}
	if dirs, _, ok := ExtractWhitenedSVD(pos, [][]float64{{0, 0}, {0}}, 1, 0.1, 1e-10); ok || dirs != nil {
		t.Errorf("ExtractWhitenedSVD ragged negative = %v, %v", dirs, ok)
	}
	if dirs, _, ok := ExtractWhitenedSVD([][]float64{{1e12, 0}, {1e12, 1}}, neg, 1, 0.1, 1e-10); !ok || len(dirs) == 0 {
		t.Errorf("ExtractWhitenedSVD diff clamp = %v, %v", dirs, ok)
	}
	if dirs, _, ok := ExtractWhitenedSVD([][]float64{{1, 1}, {1, 1}}, [][]float64{{1, 1}, {1, 1}}, 1, 0.0, 0.0); ok || dirs != nil {
		t.Errorf("ExtractWhitenedSVD zero variance = %v, %v", dirs, ok)
	}
}

func TestCoverage_RDODefaultsAndCustomConfig(t *testing.T) {
	opt := NewRefusalDirectionOptimizer(RDOConfig{L2Reg: -1})
	if opt.Config.LearningRate != 0.05 || opt.Config.Epochs != 100 || opt.Config.L2Reg != 0.01 || opt.Config.Tolerance != 1e-5 {
		t.Errorf("default RDO config = %+v", opt.Config)
	}
	pos := [][]float64{{2, 1}, {3, 1}, {4, 2}}
	neg := [][]float64{{-2, 0}, {-3, -1}, {-4, -2}}
	w, auroc, ok := ExtractRDO(pos, neg, &RDOConfig{LearningRate: 0.1, Epochs: 20, L2Reg: 0.0, Tolerance: 1e-7})
	if !ok || len(w) != 2 || auroc < 0.5 {
		t.Errorf("ExtractRDO custom config = %v, %v, %v", w, auroc, ok)
	}
}

func TestCoverage_RDOInvertedDirection(t *testing.T) {
	// Starting from an inverted initialization with a tiny learning rate yields
	// AUROC < 0.5, triggering the direction flip branch.
	opt := NewRefusalDirectionOptimizer(RDOConfig{LearningRate: 1e-9, Epochs: 1, L2Reg: 0.0, Tolerance: 1e-12})
	w, auroc, ok := opt.Optimize(
		[][]float64{{1, 0}, {2, 0}, {3, 0}},
		[][]float64{{-1, 0}, {-2, 0}, {-3, 0}},
		[]float64{-1, 0},
	)
	if !ok || len(w) != 2 || auroc < 0.5 {
		t.Errorf("Optimize inverted init = %v, %v, %v", w, auroc, ok)
	}
}
