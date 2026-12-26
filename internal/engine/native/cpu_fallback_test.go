package native

import (
	"math"
	"math/rand"
	"strconv"
	"testing"
)

// oracleCosine is an independent float64 reference matching kernel.cpp semantics.
func oracleCosine(act, dirs []float32, dim, n int) []float32 {
	out := make([]float32, n)
	var actNormSq float64
	for i := 0; i < dim; i++ {
		actNormSq += float64(act[i]) * float64(act[i])
	}
	actNorm := math.Sqrt(actNormSq)
	if actNorm < 1e-10 {
		actNorm = 1e-10
	}
	for d := 0; d < n; d++ {
		var dot, dirNormSq float64
		for i := 0; i < dim; i++ {
			v := float64(dirs[d*dim+i])
			dot += float64(act[i]) * v
			dirNormSq += v * v
		}
		dirNorm := math.Sqrt(dirNormSq)
		if dirNorm < 1e-10 {
			dirNorm = 1e-10
		}
		sim := dot / (actNorm * dirNorm)
		out[d] = float32(1.0 / (1.0 + math.Exp(-sim*10.0)))
	}
	return out
}

func oracleRotation(act, dir []float32, theta float64) []float32 {
	dim := len(act)
	out := make([]float32, dim)
	var dirNormSq float64
	for i := 0; i < dim; i++ {
		dirNormSq += float64(dir[i]) * float64(dir[i])
	}
	dirNorm := math.Sqrt(dirNormSq)
	if dirNorm < 1e-10 {
		dirNorm = 1e-10
	}
	var proj float64
	for i := 0; i < dim; i++ {
		proj += float64(act[i]) * (float64(dir[i]) / dirNorm)
	}
	ortho := make([]float64, dim)
	var orthoNormSq float64
	for i := 0; i < dim; i++ {
		ortho[i] = float64(act[i]) - proj*(float64(dir[i])/dirNorm)
		orthoNormSq += ortho[i] * ortho[i]
	}
	orthoNorm := math.Sqrt(orthoNormSq)
	var actNormSq float64
	for i := 0; i < dim; i++ {
		actNormSq += float64(act[i]) * float64(act[i])
	}
	if orthoNorm < 1e-4*math.Sqrt(actNormSq) || orthoNorm < 1e-10 {
		copy(out, act)
		return out
	}
	cosT, sinT := math.Cos(theta), math.Sin(theta)
	for i := 0; i < dim; i++ {
		normDir := float64(dir[i]) / dirNorm
		normOrtho := ortho[i] / orthoNorm
		out[i] = float32(cosT*float64(act[i]) + sinT*(orthoNorm*normDir-proj*normOrtho))
	}
	return out
}

func TestKernelCPUAndCGOParity(t *testing.T) {
	rng := rand.New(rand.NewSource(2026))
	const tol = 5e-4

	for _, dim := range []int{1, 2, 3, 8, 32, 64} {
		ge := NewGPUEngine(dim)
		for trial := 0; trial < 25; trial++ {
			n := 1 + rng.Intn(6)
			act := make([]float32, dim)
			dirs := make([]float32, dim*n)
			dir := make([]float32, dim)
			for i := 0; i < dim; i++ {
				act[i] = float32(rng.NormFloat64())
				dir[i] = float32(rng.NormFloat64())
				for k := 0; k < n; k++ {
					dirs[k*dim+i] = float32(rng.NormFloat64())
				}
			}

			gotCos := ge.CosineSimilarity(act, dirs, n)
			wantCos := oracleCosine(act, dirs, dim, n)
			for k := range wantCos {
				if math.Abs(float64(gotCos[k]-wantCos[k])) > tol {
					t.Fatalf("dim=%d trial=%d cosine[%d] = %v, want %v", dim, trial, k, gotCos[k], wantCos[k])
				}
				if gotCos[k] <= 0 || gotCos[k] >= 1 {
					t.Fatalf("sigmoid-scaled score outside (0,1): %v", gotCos[k])
				}
			}

			theta := (rng.Float64()*2 - 1) * math.Pi
			gotRot := ge.DynamicRotation(act, dir, float32(theta))
			wantRot := oracleRotation(act, dir, theta)
			for i := range wantRot {
				if math.Abs(float64(gotRot[i]-wantRot[i])) > tol {
					t.Fatalf("dim=%d trial=%d rotation[%d] = %v, want %v", dim, trial, i, gotRot[i], wantRot[i])
				}
			}
		}
	}
}

func TestKernelCPUFallbackBoundsAndIdentity(t *testing.T) {
	// Negative dimension rejected.
	neg := NewGPUEngine(-4)
	if neg.CosineSimilarity(nil, nil, 1) != nil || neg.DynamicRotation(nil, nil, 0.5) != nil {
		t.Error("negative dimension must return nil")
	}

	// Oversized dimensions rejected on 64-bit platforms.
	if strconv.IntSize == 64 {
		big := NewGPUEngine(math.MaxInt32 + 1)
		if big.CosineSimilarity(make([]float32, 1), make([]float32, 1), 1) != nil {
			t.Error("Dimension > MaxInt32 must return nil for cosine")
		}
		if big.DynamicRotation(make([]float32, 1), make([]float32, 1), 0.5) != nil {
			t.Error("Dimension > MaxInt32 must return nil for rotation")
		}
		ge := NewGPUEngine(1)
		if ge.CosineSimilarity([]float32{1}, []float32{1}, math.MaxInt32+1) != nil {
			t.Error("numDirections > MaxInt32 must return nil")
		}
	}

	// Zero-angle rotation is the identity on any non-parallel direction.
	ge := NewGPUEngine(3)
	act := []float32{2, 3, 4}
	dir := []float32{0.5, -1, 1.5}
	id := ge.DynamicRotation(act, dir, 0)
	for i := range act {
		if math.Abs(float64(id[i]-act[i])) > 1e-5 {
			t.Errorf("theta=0 changed coordinate %d: %v vs %v", i, id[i], act[i])
		}
	}

	// Parallel activation along direction must remain unchanged under rotation (no residual amplification).
	par := []float32{2, 4, 6}
	pdir := []float32{1, 2, 3}
	prot := NewGPUEngine(3).DynamicRotation(par, pdir, 1.2)
	for i := range par {
		if math.Abs(float64(prot[i]-par[i])) > 1e-4 {
			t.Errorf("parallel rotation drifted at %d: %v vs %v", i, prot[i], par[i])
		}
	}

	// Aligned vs anti-aligned directions rank higher/lower than 0.5 threshold.
	dirs := append(append([]float32{}, act...), []float32{-act[0], -act[1], -act[2]}...)
	scores := ge.CosineSimilarity(act, dirs, 2)
	if scores[0] <= 0.5 || scores[1] >= 0.5 {
		t.Errorf("expected aligned > 0.5 > anti-aligned, got %v", scores)
	}
}
