package engine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCoverage_GetIntermediateUnknownLayer(t *testing.T) {
	modelBytes, err := createDummyONNXModel(4)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "model.onnx")
	if err := os.WriteFile(path, modelBytes, 0600); err != nil {
		t.Fatal(err)
	}
	e := NewONNXEngine(path, ModelConfig{HiddenDim: 4, LayerNames: []string{"hidden_states"}})
	if err := e.Load(); err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	defer func() { _ = e.Close() }()
	if _, err := e.GetIntermediate("missing_layer", []int64{0, 1}, []int64{1, 2}); err == nil || !strings.Contains(err.Error(), "missing_layer") {
		t.Errorf("expected missing intermediate layer error, got %v", err)
	}
}
