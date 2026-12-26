package profiler

import (
	"strings"
	"testing"
)

func TestCoverage_DistributedCounts(t *testing.T) {
	p := NewDistributedProfiler(2)
	if p.NodeCount() != 2 || p.ResultCount() != 0 {
		t.Errorf("initial counts: nodes=%d results=%d", p.NodeCount(), p.ResultCount())
	}
	p.CollectResults("node-0", map[int][]float64{0: {1, 0}})
	p.CollectResults("node-1", map[int][]float64{0: {0, 1}})
	if p.ResultCount() != 2 || !p.IsComplete() {
		t.Errorf("after collect: results=%d complete=%v", p.ResultCount(), p.IsComplete())
	}
	got := p.AggregateResults()[0]
	if len(got) != 2 || got[0] <= 0 || got[1] <= 0 {
		t.Errorf("aggregated direction = %v", got)
	}
}

func TestCoverage_ProgressiveHelperBoundaries(t *testing.T) {
	if got := extractDIM(nil, [][]float64{{1, 0}}); got != nil {
		t.Errorf("extractDIM nil = %v", got)
	}
	if got := columnMean(nil); got != nil {
		t.Errorf("columnMean nil = %v", got)
	}
	if got := normalize([]float64{0, 0}); len(got) != 2 || got[0] != 0 {
		t.Errorf("normalize zero vector = %v", got)
	}
	if got := computeSignalStrength(nil, [][]float64{{1}}, [][]float64{{0}}); got != 0 {
		t.Errorf("computeSignalStrength nil = %v", got)
	}
	short := []float64{1}
	if got := averageVectors(short, []float64{1, 2}); len(got) != 1 || got[0] != 1 {
		t.Errorf("averageVectors mismatched lengths = %v", got)
	}

	p := NewProgressiveProfiler(4, 2, 0.01)
	if p.GroupCount() != 2 || p.TotalLayers() != 4 {
		t.Errorf("groups=%d layers=%d", p.GroupCount(), p.TotalLayers())
	}
	if err := p.ValidateLayerGroups(4); err != nil {
		t.Errorf("ValidateLayerGroups valid: %v", err)
	}
	if err := p.ValidateLayerGroups(3); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Errorf("out of range error = %v", err)
	}
	dup := &ProgressiveProfiler{layerGroups: [][]int{{0, 1}, {1, 2}}}
	if err := dup.ValidateLayerGroups(3); err == nil || !strings.Contains(err.Error(), "multiple groups") {
		t.Errorf("duplicate layer error = %v", err)
	}
	missing := &ProgressiveProfiler{layerGroups: [][]int{{0, 1}}}
	if err := missing.ValidateLayerGroups(4); err == nil || !strings.Contains(err.Error(), "expected 4 layers") {
		t.Errorf("missing layer error = %v", err)
	}

	// Identical positive and negative activations yield zero signal strength.
	pos := [][][]float64{{{1, 0}, {0, 1}}}
	neg := [][][]float64{{{1, 0}, {0, 1}}}
	dirs, cont := p.ProfileGroup([]int{0, 1}, pos, neg)
	if len(dirs) != 0 || cont {
		t.Errorf("zero-signal ProfileGroup = %v, %v", dirs, cont)
	}
}
