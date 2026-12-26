package main

import (
	"path/filepath"
	"testing"
	"time"

	"burnnotice/internal/profile"
)

func TestCoverage_DashboardErrorBranchesAndCallbacks(t *testing.T) {
	t.Setenv("BURNNOTICE_OTEL_ENDPOINT", "http://[::1")
	t.Setenv("BURNNOTICE_LEDGER_DSN", filepath.Join(t.TempDir(), "missing-dir", "ledger.db"))
	t.Setenv("BURNNOTICE_PROFILES_DIR", t.TempDir())

	app := buildDashboardApp()
	defer app.closeFn()

	if app.killSwitch == nil || app.profMgr == nil {
		t.Fatal("dashboard app should expose kill switch and profile manager")
	}
	app.killSwitch.Trigger("coverage-test")

	// The worker pool is already running; give it time to execute the no-op handler.
	app.profMgr.Submit(&profile.Job{ID: "coverage-job", ModelID: "test-model"})
	time.Sleep(20 * time.Millisecond)
}

func TestCoverage_ResolvePort(t *testing.T) {
	t.Setenv("PORT", "")
	if got := resolvePort(); got != "8080" {
		t.Errorf("default port = %q, want 8080", got)
	}
	t.Setenv("PORT", "9091")
	if got := resolvePort(); got != "9091" {
		t.Errorf("configured port = %q, want 9091", got)
	}
}
