package sae

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

func TestCoverage_AlignmentHelpers(t *testing.T) {
	if got := computeLinearCKAMatrices(nil, nil); got != 0 {
		t.Errorf("empty CKA = %v", got)
	}
	if got := computeLinearCKAMatrices([][]float64{{1, 2}, {1, 2}}, [][]float64{{1, 2}, {1, 2}}); got != 0 {
		t.Errorf("zero-variance CKA = %v", got)
	}
	if got := computeLinearCKAMatrices([][]float64{{1, 0}, {0, 1}}, [][]float64{{1, 0}, {0, 1}}); math.Abs(got-1.0) > 1e-9 {
		t.Errorf("identical CKA = %v, want 1", got)
	}
	if got := centerColumns(nil); len(got) != 0 {
		t.Errorf("centerColumns nil = %v", got)
	}
	if got := transposeMatrix([][]float64{{1, 2}, {3}}, 2); got[1][1] != 0 {
		t.Errorf("ragged transpose = %v", got)
	}
	if got := alignedDecoderCosine([]float64{1, 0}, nil); got != 0 {
		t.Errorf("empty alignedDecoderCosine = %v", got)
	}
	if got := sliceCosine(nil, []float64{1}); got != 0 {
		t.Errorf("zero-norm sliceCosine = %v", got)
	}
	if got := normalizeSlice(nil); len(got) != 0 {
		t.Errorf("normalizeSlice nil = %v", got)
	}
	if got := normalizeSlice([]float64{3, 4}); math.Abs(got[0]-0.6) > 1e-9 {
		t.Errorf("normalizeSlice([3,4]) = %v", got)
	}
}

func TestCoverage_AnalyzeFeatureAbsorptionEmptyConcepts(t *testing.T) {
	loader := &SAELoader{}
	w := &SAEWeights{
		InputDim:       2,
		FeatureCount:   2,
		DecoderWeights: [][]float64{{1, 0}, {0, 1}},
		EncoderWeights: [][]float64{{1, 0}, {0, 1}},
		EncoderBias:    []float64{0, 0},
		DecoderBias:    []float64{0, 0},
	}
	if err := loader.LoadFromMemory(w); err != nil {
		t.Fatal(err)
	}
	acts := [][]float64{{1, 0}, {0, 1}, {0, 0}}
	rep, err := AnalyzeFeatureAbsorption(loader, acts, nil)
	if err != nil {
		t.Fatalf("AnalyzeFeatureAbsorption with empty concepts: %v", err)
	}
	if rep.FeatureCount != 2 {
		t.Errorf("FeatureCount = %d, want 2", rep.FeatureCount)
	}
	if _, err := AlignSAEDictionaries(loader, loader, acts, acts, 1); err != nil {
		t.Errorf("AlignSAEDictionaries topK=1: %v", err)
	}
}

func TestCoverage_NPYHeaderParsing(t *testing.T) {
	build := func(version byte, header string) []byte {
		var buf []byte
		buf = append(buf, []byte("\x93NUMPY")...)
		buf = append(buf, version)
		buf = append(buf, 0) // padding byte before header length field
		if version == 1 {
			buf = append(buf, byte(len(header)), 0)
		} else {
			var hlen [4]byte
			binary.LittleEndian.PutUint32(hlen[:], uint32(len(header)))
			buf = append(buf, hlen[:]...)
		}
		buf = append(buf, []byte(header)...)
		return buf
	}
	v1 := build(1, "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }")
	shape, fortran, err := readNpyHeader(v1)
	if err != nil || fortran || len(shape) != 2 || shape[0] != 2 || shape[1] != 3 {
		t.Errorf("v1 header: shape=%v fortran=%v err=%v", shape, fortran, err)
	}
	if off := findNpyDataOffset(v1); off != 10+len("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }") {
		t.Errorf("v1 data offset = %d", off)
	}
	v2 := build(2, "{'descr': '<f4', 'fortran_order': True, 'shape': (4,), }")
	shape, fortran, err = readNpyHeader(v2)
	if err != nil || !fortran || len(shape) != 1 || shape[0] != 4 {
		t.Errorf("v2 header: shape=%v fortran=%v err=%v", shape, fortran, err)
	}
	if off := findNpyDataOffset(v2); off != 12+len("{'descr': '<f4', 'fortran_order': True, 'shape': (4,), }") {
		t.Errorf("v2 data offset = %d", off)
	}
	// Parse escaped quotes inside string values (L584-585).
	escaped := build(1, `{'descr': '<f4', 'fortran_order': False, 'shape': (2,), 'note': 'a"b'}`)
	if _, _, err := readNpyHeader(escaped); err != nil {
		t.Errorf("escaped quote header: %v", err)
	}
	if got := npyHeaderToJSON("{'a': True, 'b': False, 'c': (1, 2), 'd': 'x\"y'}"); !strings.Contains(got, ": true") || !strings.Contains(got, ": false") || !strings.Contains(got, `\"`) {
		t.Errorf("npyHeaderToJSON = %s", got)
	}
	// Error paths.
	v2short := append([]byte("\x93NUMPY"), 2, 0, 0, 0)
	if _, _, err := readNpyHeader(v2short); err == nil {
		t.Error("expected v2 short header error")
	}
	badVer := append([]byte("\x93NUMPY"), 3, 0, 0)
	if _, _, err := readNpyHeader(badVer); err == nil {
		t.Error("expected unsupported version error")
	}
	// Verify header sanitization handles unsupported dtype.
	badDtype := build(1, "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }")
	if _, _, err := readNpyHeader(badDtype); err == nil {
		t.Error("expected unsupported dtype error")
	}
	if _, _, err := readNpyHeader(append([]byte("\x93NUMPY"), 1, 0)); err == nil {
		t.Error("expected short v1 header error")
	}
	if got := npyHeaderToJSON("plain"); got != "plain" {
		t.Errorf("npyHeaderToJSON plain = %q", got)
	}
	if _, err := parseNpyMatrix(badDtype); err == nil {
		t.Error("expected parseNpyMatrix header error")
	}
	if _, err := parseNpyVector(v1); err == nil {
		t.Error("expected parseNpyVector 2D shape error")
	}
	if err := (&SAELoader{}).LoadDictionary("model.json", "/nonexistent/sae-config.json"); err == nil {
		t.Error("expected missing config error")
	}
	if err := (&SAELoader{}).LoadGemmaScope("/nonexistent/weights.npz", ""); err == nil {
		t.Error("expected missing npz error")
	}
}
