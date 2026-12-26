package wasm

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func buildWASMSection(id byte, content []byte) []byte {
	var b bytes.Buffer
	b.WriteByte(id)
	b.Write(leb128(uint32(len(content))))
	b.Write(content)
	return b.Bytes()
}

func buildCustomModule(typeContent, funcContent, memContent, exportContent, codeContent []byte) []byte {
	var buf bytes.Buffer
	buf.Write([]byte{0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00})
	if len(typeContent) > 0 {
		buf.Write(buildWASMSection(1, typeContent))
	}
	if len(funcContent) > 0 {
		buf.Write(buildWASMSection(3, funcContent))
	}
	if len(memContent) > 0 {
		buf.Write(buildWASMSection(5, memContent))
	}
	if len(exportContent) > 0 {
		buf.Write(buildWASMSection(7, exportContent))
	}
	if len(codeContent) > 0 {
		buf.Write(buildWASMSection(10, codeContent))
	}
	return buf.Bytes()
}

func loadCustomModule(t *testing.T, code []byte) *WASMBackend {
	t.Helper()
	path := filepath.Join(t.TempDir(), "module.wasm")
	if err := os.WriteFile(path, code, 0600); err != nil {
		t.Fatal(err)
	}
	b, err := NewWASMBackend(path)
	if err != nil {
		t.Fatalf("NewWASMBackend: %v", err)
	}
	t.Cleanup(func() { _ = b.Close() })
	return b
}

func TestCoverage_ForwardNoResults(t *testing.T) {
	// Type 0: (i32) -> (); body: end.
	mod := buildCustomModule(
		[]byte{0x01, 0x60, 0x01, 0x7f, 0x00},
		[]byte{0x01, 0x00},
		[]byte{0x01, 0x00, 0x01},
		[]byte{
			0x02,
			0x06, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0x00,
			0x07, 'f', 'o', 'r', 'w', 'a', 'r', 'd', 0x00, 0x00,
		},
		[]byte{0x01, 0x02, 0x00, 0x0b},
	)
	b := loadCustomModule(t, mod)
	if _, err := b.Forward([]float32{1}); err == nil || !strings.Contains(err.Error(), "forward returned no results") {
		t.Errorf("Forward no results error = %v", err)
	}
}

func TestCoverage_ForwardReadOutOfRange(t *testing.T) {
	// Return 20000 floats (80KB) from a 1-page (64KB) memory.
	body := []byte{0x00, 0x41, 0xa0, 0x9c, 0x01, 0x0b} // i32.const 20000, end
	code := append([]byte{0x01, byte(len(body))}, body...)
	mod := buildCustomModule(
		[]byte{0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f},
		[]byte{0x01, 0x00},
		[]byte{0x01, 0x00, 0x01},
		[]byte{
			0x02,
			0x06, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0x00,
			0x07, 'f', 'o', 'r', 'w', 'a', 'r', 'd', 0x00, 0x00,
		},
		code,
	)
	b := loadCustomModule(t, mod)
	if _, err := b.Forward([]float32{1}); err == nil || !strings.Contains(err.Error(), "failed to read output") {
		t.Errorf("Forward read error = %v", err)
	}
}

func TestCoverage_GetIntermediateNoMemoryExport(t *testing.T) {
	mod := buildCustomModule(
		[]byte{
			0x02,
			0x60, 0x01, 0x7f, 0x01, 0x7f, // (i32)->(i32) for forward
			0x60, 0x01, 0x7f, 0x02, 0x7f, 0x7f, // (i32)->(i32,i32) for get_intermediate
		},
		[]byte{0x02, 0x00, 0x01},
		[]byte{0x01, 0x00, 0x01},
		[]byte{
			0x02,
			0x07, 'f', 'o', 'r', 'w', 'a', 'r', 'd', 0x00, 0x00,
			0x10, 'g', 'e', 't', '_', 'i', 'n', 't', 'e', 'r', 'm', 'e', 'd', 'i', 'a', 't', 'e', 0x00, 0x01,
		},
		[]byte{
			0x02,
			0x04, 0x00, 0x20, 0x00, 0x0b,
			0x06, 0x00, 0x41, 0x00, 0x41, 0x04, 0x0b,
		},
	)
	b := loadCustomModule(t, mod)
	if _, err := b.GetIntermediate(0); err == nil || !strings.Contains(err.Error(), "no exported memory") {
		t.Errorf("GetIntermediate no memory error = %v", err)
	}
}

func TestCoverage_InstantiateAfterRuntimeClosed(t *testing.T) {
	b := loadCustomModule(t, buildTestModule())
	if err := b.runtime.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := b.Forward([]float32{1}); err == nil || !strings.Contains(err.Error(), "instantiate module") {
		t.Errorf("Forward instantiate error = %v", err)
	}
	if _, err := b.GetIntermediate(0); err == nil || !strings.Contains(err.Error(), "instantiate module") {
		t.Errorf("GetIntermediate instantiate error = %v", err)
	}
}
