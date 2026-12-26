//go:build cgo

package engine

import (
	"fmt"
	"os"
	"sync"

	"github.com/yalue/onnxruntime_go"
)

var (
	onnxEnvInit sync.Once
	onnxEnvErr  error

	// Injectable tensor constructors and runner keep ORT error paths testable
	// without requiring a native libonnxruntime shared library in CI.
	newORTInputTensor = func(shape []int64, data []int64) (ortTensor, error) {
		t, err := onnxruntime_go.NewTensor(shape, data)
		if err != nil {
			return nil, err
		}
		return ortTensorHandle{value: t}, nil
	}
	newORTOutputTensor = func(shape []int64, data []float32) (ortTensor, error) {
		t, err := onnxruntime_go.NewTensor(shape, data)
		if err != nil {
			return nil, err
		}
		return ortTensorHandle{value: t}, nil
	}
)

type ortTensor interface {
	Destroy() error
	raw() any
}

type ortTensorHandle struct {
	value onnxruntime_go.Value
}

func (h ortTensorHandle) Destroy() error { return h.value.Destroy() }
func (h ortTensorHandle) raw() any       { return h.value }

func ortValues(ts []ortTensor) []onnxruntime_go.Value {
	vals := make([]onnxruntime_go.Value, len(ts))
	for i, t := range ts {
		vals[i] = t.raw().(onnxruntime_go.Value)
	}
	return vals
}

type ortRunner interface {
	Run(inputs, outputs []ortTensor) error
	Destroy() error
}

type ortNativeRunner struct {
	s *onnxruntime_go.DynamicAdvancedSession
}

func (r ortNativeRunner) Run(inputs, outputs []ortTensor) error {
	return r.s.Run(ortValues(inputs), ortValues(outputs))
}

func (r ortNativeRunner) Destroy() error { return r.s.Destroy() }

type ortSession struct {
	s ortRunner
}

func (o *ortSession) Run(input []int64, inShape []int64, output []float32, outShape []int64) error {
	inTensor, err := newORTInputTensor(inShape, input)
	if err != nil {
		return fmt.Errorf("create input tensor: %w", err)
	}
	defer func() { _ = inTensor.Destroy() }()
	outTensor, err := newORTOutputTensor(outShape, output)
	if err != nil {
		return fmt.Errorf("create output tensor: %w", err)
	}
	defer func() { _ = outTensor.Destroy() }()
	return o.s.Run([]ortTensor{inTensor}, []ortTensor{outTensor})
}

func (o *ortSession) Destroy() error {
	return o.s.Destroy()
}

// newORTSession initializes the ONNX Runtime environment once and creates a
// native inference session. It returns errORTUnavailable when the runtime
// environment cannot be initialized, so callers can fall back to protoSession.
func newORTSession(modelPath string, inputNames, outputNames []string) (onnxSession, error) {
	onnxEnvInit.Do(func() {
		if !onnxruntime_go.IsInitialized() {
			libPath := os.Getenv("ONNX_RUNTIME_LIB")
			if libPath != "" {
				onnxruntime_go.SetSharedLibraryPath(libPath)
			}
			onnxEnvErr = onnxruntime_go.InitializeEnvironment()
		}
	})
	if onnxEnvErr != nil {
		return nil, errORTUnavailable
	}
	session, err := onnxruntime_go.NewDynamicAdvancedSession(
		modelPath,
		inputNames,
		outputNames,
		nil,
	)
	if err != nil {
		return nil, fmt.Errorf("create session: %w", err)
	}
	return &ortSession{s: ortNativeRunner{s: session}}, nil
}
