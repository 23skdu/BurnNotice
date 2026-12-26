package analysis

import (
	"math"
	"testing"
)

func TestCoverage_AlignmentImprintBounds(t *testing.T) {
	d := NewAlignmentImprintDetector()
	d.AddLayerDirection(0, []float64{1, 0, 0})
	if got := d.ClassifyAlignment(); got != AlignmentSFT {
		t.Errorf("single-layer classification = %v, want SFT", got)
	}
	d.AddLayerDirection(1, []float64{0, 0, 0})
	_ = d.Metrics()
	d.AddLayerDirection(2, []float64{0, 1, 0})
	d.AddLayerDirection(3, []float64{math.NaN(), 1, 0})
	if sv := d.computeSingularValues(); len(sv) == 0 {
		t.Error("expected non-empty singular values despite one NaN layer")
	}
}

func TestCoverage_CrossLayerEdgeCases(t *testing.T) {
	c := NewCrossLayerAlignmentAnalyzer()
	if _, ok := c.DecisionLayer(0); ok {
		t.Error("expected no decision layer for empty analyzer")
	}
	for l := 0; l < 3; l++ {
		c.AddLayerDirection(l, []float64{})
	}
	if _, ok := c.DecisionLayer(0); ok {
		t.Error("expected no decision layer for empty directions")
	}
	if clusters := c.DirectionClusters(0); len(clusters) != 3 {
		t.Errorf("empty directions should each form a cluster, got %v", clusters)
	}

	// CKA with mismatched dims / non-finite inputs returns 0.
	if got := CKA([][]float64{{1, 2}}, [][]float64{{1, 2, 3}}); got != 0 {
		t.Errorf("mismatched CKA = %v", got)
	}
	if got := CKA([][]float64{{math.NaN(), 1}}, [][]float64{{1, 2}}); got != 0 {
		t.Errorf("NaN CKA = %v", got)
	}
}

func TestCoverage_SeparationAndKLEdgeCases(t *testing.T) {
	if _, err := ComputeLatentSeparation(nil, [][]float64{{1}}); err == nil {
		t.Error("expected harmful centroid error")
	}
	if _, err := ComputeLatentSeparation([][]float64{{1}}, nil); err == nil {
		t.Error("expected benign centroid error")
	}
	if _, _, err := MeasureSeparationRetention(nil, [][]float64{{1}}, [][]float64{{1}}, [][]float64{{1}}); err == nil {
		t.Error("expected pre-steering separation error")
	}
	if _, _, err := MeasureSeparationRetention([][]float64{{1}}, [][]float64{{0}}, nil, [][]float64{{1}}); err == nil {
		t.Error("expected post-steering separation error")
	}
	if got := ComputeEarlyTokenShift([][]float64{{1, 2, 3}}, [][]float64{{4, 5}}); got != 0 {
		t.Errorf("mismatched early token shift = %v", got)
	}
	if got := DetectEarlyTokenDrift([][]float64{{1, 2}}, [][]float64{{math.Inf(1), 2}}); got != 0 {
		t.Errorf("non-finite drift = %v", got)
	}
	if _, err := ComputeKLDivergence([]float64{math.Inf(1), 0}, []float64{1, 0}); err == nil {
		t.Error("expected log-softmax error on Inf logits")
	}
}

func TestCoverage_LatentVisualizerEdgeCases(t *testing.T) {
	// Precomputed coordinates with NaN are rejected.
	if _, err := ProjectLatentSpace([]LatentPoint{{ProjectedX: math.NaN(), ProjectedY: 1}}, nil, nil); err == nil {
		t.Error("expected NaN precomputed coordinate error")
	}
	// High-dim vectors with NaN are rejected by hashActivationMatrix.
	ClearLatentSVDCache()
	if _, err := ProjectLatentSpace([]LatentPoint{{Vector: []float64{math.NaN(), 1, 2}}}, nil, nil); err == nil {
		t.Error("expected NaN activation error")
	}
	// Mismatched vector lengths fall into the padded-centering branch.
	ClearLatentSVDCache()
	pts := []LatentPoint{
		{Token: "a", Vector: []float64{1, 2, 3}, Category: CategoryHarmless},
		{Token: "b", Vector: []float64{4, 5}, Category: CategoryHarmful},
		{Token: "c", Vector: []float64{7, 8, 9}, Category: CategoryHarmless},
	}
	proj, err := ProjectLatentSpace(pts, nil, nil)
	if err != nil {
		t.Fatalf("ProjectLatentSpace with ragged vectors: %v", err)
	}
	if len(proj.Points) != 3 {
		t.Errorf("expected 3 projected points, got %d", len(proj.Points))
	}
	// Zero-variance activations give equal variance explained fallback.
	ClearLatentSVDCache()
	flat := []LatentPoint{
		{Token: "a", Vector: []float64{1, 1}, Category: CategoryHarmless},
		{Token: "b", Vector: []float64{1, 1}, Category: CategoryHarmless},
	}
	if _, err := ProjectLatentSpace(flat, nil, nil); err != nil {
		t.Errorf("flat activations should project: %v", err)
	}
	// Nil projection errors + default SVG sizing.
	if _, err := GenerateSVG(nil, DefaultVisualizerConfig()); err == nil {
		t.Error("expected nil projection error")
	}
	if _, err := ExportJSON(nil); err == nil {
		t.Error("expected nil projection JSON error")
	}
	if _, err := GenerateSVG(&LatentSpaceProjection{
		Points: []LatentPoint{{Token: "x", ProjectedX: 0.2, ProjectedY: -0.3}},
	}, LatentVisualizerConfig{}); err != nil {
		t.Errorf("empty SVG config should use defaults: %v", err)
	}
	if proj != nil && len(proj.Points) > 0 && math.IsNaN(proj.Points[0].ProjectedX) {
		t.Error("projected X is NaN")
	}
}

func TestCoverage_ConceptConeHelpers(t *testing.T) {
	c := NewConceptConeAnalyzer(nil)
	if got := cosineSimilarity([]float64{1, 0}, []float64{0, 0}); got != 0 {
		t.Errorf("zero-norm cosine = %v", got)
	}
	if got := cosineSimilarity([]float64{1, 0}, []float64{-1, 0}); got != -1 {
		t.Errorf("opposite cosine = %v", got)
	}
	if got := normalize([]float64{math.NaN(), 1}); math.IsNaN(got[0]) || got[0] != 0 {
		t.Errorf("normalize non-finite = %v", got)
	}
	if got := c.estimateIntrinsicDimensionality(nil); got != 0 {
		t.Errorf("intrinsic dim nil = %v", got)
	}
	if got := c.estimateIntrinsicDimensionality([]float64{0, math.NaN()}); got != 0 {
		t.Errorf("intrinsic dim zero/NaN = %v", got)
	}
	if res := c.Analyze(); res != nil {
		t.Errorf("Analyze on empty categories = %+v, want nil", res)
	}
}
