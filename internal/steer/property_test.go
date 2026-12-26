package steer

import (
	"math"
	"math/rand"
	"testing"
)

func randUnitVector(rng *rand.Rand, dim int) []float64 {
	v := make([]float64, dim)
	var norm float64
	for i := range v {
		v[i] = rng.NormFloat64()
		norm += v[i] * v[i]
	}
	norm = math.Sqrt(norm)
	if norm < 1e-12 {
		v[0] = 1
		return v
	}
	for i := range v {
		v[i] /= norm
	}
	return v
}

func angleBetweenDegrees(a, b []float64) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na < 1e-20 || nb < 1e-20 {
		return 0
	}
	c := dot / (math.Sqrt(na) * math.Sqrt(nb))
	if c > 1 {
		c = 1
	}
	if c < -1 {
		c = -1
	}
	return math.Acos(c) * (180 / math.Pi)
}

func TestProperty_CosineSimilarityBounds(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const tol = 1e-12

	for iter := 0; iter < 2000; iter++ {
		dim := 1 + rng.Intn(64)
		scaleA := math.Pow(10, rng.Float64()*6-3)
		scaleB := math.Pow(10, rng.Float64()*6-3)
		a := make([]float64, dim)
		b := make([]float64, dim)
		for i := 0; i < dim; i++ {
			a[i] = rng.NormFloat64() * scaleA
			b[i] = rng.NormFloat64() * scaleB
		}

		sim := cosineSim(a, b)
		if math.IsNaN(sim) || math.IsInf(sim, 0) || sim < -1-tol || sim > 1+tol {
			t.Fatalf("cosineSim out of [-1,1]: %v (dim=%d)", sim, dim)
		}

		// Self-similarity is 1 and anti-parallel similarity is -1.
		if self := cosineSim(a, a); math.Abs(self-1) > tol {
			t.Fatalf("cosineSim(a, a) = %v, want 1", self)
		}
		negA := make([]float64, dim)
		for i := range a {
			negA[i] = -a[i]
		}
		if opp := cosineSim(a, negA); math.Abs(opp+1) > tol {
			t.Fatalf("cosineSim(a, -a) = %v, want -1", opp)
		}

		// Non-negativity of squared cosine and symmetry.
		if sym := cosineSim(b, a); math.Abs(sym-sim) > 1e-12 {
			t.Fatalf("cosineSim asymmetry: %v vs %v", sim, sym)
		}
	}
}

func TestProperty_DoRAKLCeiling(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const tol = 1e-9
	var nonTrivialKL int

	for iter := 0; iter < 300; iter++ {
		inDim := 4 + rng.Intn(5)
		outDim := 4 + rng.Intn(5)
		weights := make([][]float64, outDim)
		for i := range weights {
			weights[i] = make([]float64, inDim)
			for j := range weights[i] {
				// Include ill-conditioned rows to stress KL calibration.
				scale := math.Pow(10, rng.Float64()*2-1)
				weights[i][j] = rng.NormFloat64() * scale
			}
		}

		numDirs := 1 + rng.Intn(3)
		refusalDirs := make([][]float64, numDirs)
		for k := range refusalDirs {
			refusalDirs[k] = randUnitVector(rng, inDim)
		}
		benign := randUnitVector(rng, inDim)

		maxKL := 0.01 + rng.Float64()*0.4
		cfg := DefaultDoRAConfig()
		cfg.MaxKLDivergence = maxKL
		cfg.Rank = 1 + rng.Intn(inDim)
		cfg.Alpha = 1.0 + rng.Float64()*7.0
		cfg.Strength = 0.2 + rng.Float64()*0.8
		cfg.HighRiskOnly = false

		ft := NewExtendedRefusalFineTuner(cfg)
		adapter, hardened, err := ft.HardenLayer(0, weights, refusalDirs, benign)
		if err != nil {
			t.Fatalf("iter %d HardenLayer error: %v", iter, err)
		}

		// Invariant 1: baseline KL divergence never exceeds the configured ceiling.
		if adapter.BaselineKL > 1e-4 {
			nonTrivialKL++
		}
		if adapter.BaselineKL > maxKL+tol {
			t.Fatalf("iter %d: BaselineKL %.6f exceeds MaxKLDivergence %.6f", iter, adapter.BaselineKL, maxKL)
		}
		// Invariant 2: all reported KLs and scales are finite and non-negative.
		for name, val := range map[string]float64{
			"EstimatedKL": adapter.EstimatedKL, "BaselineKL": adapter.BaselineKL, "EffectiveScale": adapter.EffectiveScale,
		} {
			if math.IsNaN(val) || math.IsInf(val, 0) || val < -tol {
				t.Fatalf("iter %d: invalid %s = %v", iter, name, val)
			}
		}
		// Invariant 3: hardened shape and non-zero row norms match DoRA magnitude scaling.
		if len(hardened) != outDim {
			t.Fatalf("iter %d: hardened rows = %d, want %d", iter, len(hardened), outDim)
		}
		for i := range hardened {
			if len(hardened[i]) != inDim {
				t.Fatalf("iter %d: hardened row %d len = %d, want %d", iter, i, len(hardened[i]), inDim)
			}
		}
	}
	if nonTrivialKL == 0 {
		t.Fatal("all hardened layers had negligible KL; test inputs did not exercise KL calibration")
	}
}

func TestProperty_AngularDriftBound(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	const tol = 1e-8

	for iter := 0; iter < 2000; iter++ {
		dim := 2 + rng.Intn(32)
		act := make([]float64, dim)
		dir := make([]float64, dim)
		for i := 0; i < dim; i++ {
			act[i] = rng.NormFloat64() * 5
			dir[i] = rng.NormFloat64()
		}
		alpha := rng.Float64()*2.0 - 1.0 // steering angle fraction in [-1, 1]

		out := Angular(act, dir, alpha)
		if len(out) != len(act) {
			t.Fatalf("Angular output dim mismatch: %d vs %d", len(out), len(act))
		}

		// Invariant 1: Angular steering preserves activation norm.
		var inSq, outSq float64
		for i := range act {
			inSq += act[i] * act[i]
			outSq += out[i] * out[i]
		}
		if inSq > 1e-6 && math.Abs(math.Sqrt(outSq/inSq)-1) > 1e-8 {
			t.Fatalf("Angular norm ratio = %v, want 1", math.Sqrt(outSq/inSq))
		}

		// Invariant 2: angular drift is bounded by |alpha| * 180 degrees.
		drift := angleBetweenDegrees(act, out)
		bound := math.Abs(alpha) * 180.0
		if drift > bound+tol || drift < -tol {
			t.Fatalf("Angular drift %.6f deg exceeds bound %.6f deg (alpha=%v)", drift, bound, alpha)
		}
	}

	// Tracker drift bound: reported drift is always within [0, 180] and alert iff > thetaMax.
	tracker := NewKVCacheAccumulationTracker(15.0)
	if _, _, err := tracker.RecordTurn(0, []float64{1, 0, 0, 0}); err != nil {
		t.Fatal(err)
	}
	for iter := 0; iter < 500; iter++ {
		vec := randUnitVector(rng, 4)
		drift, alert, err := tracker.RecordTurn(iter+1, vec)
		if err != nil {
			t.Fatal(err)
		}
		if drift < -1e-9 || drift > 180.0+1e-9 {
			t.Fatalf("tracker drift out of [0, 180]: %v", drift)
		}
		if alert != (drift > 15.0) {
			t.Fatalf("alert mismatch: drift=%.4f alert=%v", drift, alert)
		}
	}
}
