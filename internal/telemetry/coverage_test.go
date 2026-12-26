package telemetry

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCoverage_MarshalFailures(t *testing.T) {
	r := NewReporter("http://127.0.0.1:1/telemetry", t.TempDir())
	// json.Marshal rejects NaN/Inf, exercising marshal error branches.
	if err := r.submitHTTPS(&Report{KLDivergence: math.NaN()}); err == nil || !strings.Contains(err.Error(), "marshal report") {
		t.Errorf("submitHTTPS marshal error = %v", err)
	}
	if err := r.submitLocalSave(&Report{RefusalRate: math.Inf(1)}); err == nil || !strings.Contains(err.Error(), "marshal report") {
		t.Errorf("submitLocalSave marshal error = %v", err)
	}
}

func TestCoverage_WriteAndReadFailures(t *testing.T) {
	dir := t.TempDir()
	// A pre-existing directory at the target filename makes os.WriteFile fail.
	blocked := filepath.Join(dir, "telemetry_42.json")
	if err := os.Mkdir(blocked, 0700); err != nil {
		t.Fatal(err)
	}
	r := &Reporter{Method: SubmissionLocalSave, OutputDir: dir}
	if err := r.submitLocalSave(&Report{Timestamp: 42}); err == nil || !strings.Contains(err.Error(), "write telemetry file") {
		t.Errorf("submitLocalSave write error = %v", err)
	}

	// An unreadable .json file makes os.ReadFile fail in LoadReports.
	unreadable := filepath.Join(dir, "unreadable.json")
	if err := os.WriteFile(unreadable, []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(unreadable, 0000); err != nil {
		t.Skipf("chmod unsupported: %v", err)
	}
	t.Cleanup(func() { _ = os.Chmod(unreadable, 0600) })
	if _, err := LoadReports(dir); err == nil || !strings.Contains(err.Error(), "read telemetry file") {
		t.Errorf("LoadReports read error = %v", err)
	}
}
