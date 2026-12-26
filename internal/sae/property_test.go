package sae

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestProperty_SAECosineAndMetricRanges(t *testing.T) {
	rng := rand.New(rand.NewSource(1234))
	const tol = 1e-12

	for iter := 0; iter < 250; iter++ {
		inDim := 4 + rng.Intn(6)
		featCount := 6 + rng.Intn(10)
		enc := make([][]float64, featCount)
		dec := make([][]float64, featCount)
		for f := 0; f < featCount; f++ {
			enc[f] = make([]float64, inDim)
			dec[f] = make([]float64, inDim)
			for j := 0; j < inDim; j++ {
				enc[f][j] = rng.NormFloat64()
				dec[f][j] = rng.NormFloat64()
			}
		}

		loader := &SAELoader{}
		if err := loader.LoadFromMemory(&SAEWeights{
			Family:         SAEGemmaScope,
			FeatureCount:   featCount,
			InputDim:       inDim,
			EncoderWeights: enc,
			DecoderWeights: dec,
		}); err != nil {
			t.Fatal(err)
		}

		numSamples := 8 + rng.Intn(24)
		activations := make([][]float64, numSamples)
		for s := range activations {
			activations[s] = make([]float64, inDim)
			for j := 0; j < inDim; j++ {
				activations[s][j] = rng.NormFloat64() * 2
			}
			for f := 0; f < featCount; f++ {
				sim := sliceCosine(dec[f], activations[s])
				if math.IsNaN(sim) || sim < -1-tol || sim > 1+tol {
					t.Fatalf("sliceCosine out of bounds: %v", sim)
				}
			}
		}

		concepts := map[string][]float64{
			"truth":     make([]float64, inDim),
			"harm":      make([]float64, inDim),
			"refusal":   make([]float64, inDim),
			"coherence": make([]float64, inDim),
		}
		for name := range concepts {
			for j := 0; j < inDim; j++ {
				concepts[name][j] = rng.NormFloat64()
			}
		}

		report, err := AnalyzeFeatureAbsorption(loader, activations, concepts)
		if err != nil {
			t.Fatalf("AnalyzeFeatureAbsorption: %v", err)
		}

		assertUnitRange := func(label string, v float64) {
			t.Helper()
			if math.IsNaN(v) || math.IsInf(v, 0) || v < -tol || v > 1+tol {
				t.Fatalf("iter %d: %s = %v outside [0, 1]", iter, label, v)
			}
		}

		assertUnitRange("ActiveCoverage", report.ActiveCoverage)
		assertUnitRange("DeadFeatureRatio", report.DeadFeatureRatio)
		assertUnitRange("MeanReconstructionR2", report.MeanReconstructionR2)
		assertUnitRange("MeanPolysemanticity", report.MeanPolysemanticity)
		assertUnitRange("AbsorptionRate", report.AbsorptionRate)
		if math.Abs((report.ActiveCoverage+report.DeadFeatureRatio)-1.0) > tol {
			t.Fatalf("ActiveCoverage + DeadFeatureRatio != 1: %v + %v", report.ActiveCoverage, report.DeadFeatureRatio)
		}
		if report.MeanL0Sparsity < -tol || report.MeanL0Sparsity > float64(featCount)+tol {
			t.Fatalf("MeanL0Sparsity = %v outside [0, %d]", report.MeanL0Sparsity, featCount)
		}

		for i, poly := range report.FeaturePolysemanticity {
			assertUnitRange(fmt.Sprintf("FeaturePolysemanticity[%d]", i), poly)
		}
		if len(report.FeaturePolysemanticity) != featCount {
			t.Fatalf("FeaturePolysemanticity length = %d, want %d", len(report.FeaturePolysemanticity), featCount)
		}
		if len(report.ConceptMetrics) != len(concepts) {
			t.Fatalf("ConceptMetrics length = %d, want %d", len(report.ConceptMetrics), len(concepts))
		}
		for name, m := range report.ConceptMetrics {
			assertUnitRange(name+".DecoderCosine", m.DecoderCosine)
			assertUnitRange(name+".EncoderActivationRate", m.EncoderActivationRate)
			assertUnitRange(name+".ChildCaptureRatio", m.ChildCaptureRatio)
			assertUnitRange(name+".AbsorptionScore", m.AbsorptionScore)
			if m.PrimaryFeatureIndex < 0 || m.PrimaryFeatureIndex >= featCount {
				t.Fatalf("PrimaryFeatureIndex = %d out of range", m.PrimaryFeatureIndex)
			}
			if m.IsAbsorbed != (m.AbsorptionScore >= 0.20) {
				t.Fatalf("IsAbsorbed mismatch for %s: %v with score %v", name, m.IsAbsorbed, m.AbsorptionScore)
			}
		}
	}
}
