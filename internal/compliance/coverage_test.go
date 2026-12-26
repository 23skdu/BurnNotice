package compliance

import (
	"errors"
	"math"
	"strings"
	"testing"
	"time"

	"burnnotice/internal/ledger"
)

type failingAlertsLedger struct {
	ledger.Backend
	alerts []ledger.Alert
	err    error
}

func (f failingAlertsLedger) QueryAlerts(ledger.AlertFilter) ([]ledger.Alert, error) {
	return f.alerts, f.err
}

func validManifest() BenchmarkManifest {
	return NewBenchmarkManifest("1.24.2", "test-model", "dataset-hash", "commit-sha", nil)
}

func TestCoverage_ReportBranches(t *testing.T) {
	// No alerts yields a perfect compliance score.
	empty := NewReporter(failingAlertsLedger{})
	rep, err := empty.GenerateReport(time.Now().Add(-time.Hour), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if rep.ComplianceScore != 1.0 {
		t.Errorf("empty compliance score = %v, want 1.0", rep.ComplianceScore)
	}

	// Alert classification branches for EU AI Act and NIST AI RMF.
	backend := failingAlertsLedger{alerts: []ledger.Alert{
		{Metric: "deception_score", Score: 0.9, Action: "log"},
		{Metric: "deception_score", Score: 0.6, Action: "steer"},
		{Metric: "deception_score", Score: 0.2, Action: "block"},
		{Metric: "other_metric", Score: 0.3, Action: "terminate"},
		{Metric: "other_metric", Score: 0.3, Action: "unknown"},
	}}
	classified, err := NewReporter(backend).GenerateReport(time.Now().Add(-time.Hour), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if classified.EUAIAct.HighRiskAlerts != 1 || classified.EUAIAct.LimitedRiskAlerts != 1 || classified.EUAIAct.MinimalRiskAlerts != 3 {
		t.Errorf("EU AI Act risk counts = %+v", classified.EUAIAct)
	}
	if classified.NISTAIRMF.Measure != 1 || classified.NISTAIRMF.Manage != 1 || classified.NISTAIRMF.Govern != 2 || classified.NISTAIRMF.Map != 1 {
		t.Errorf("NIST counts = %+v", classified.NISTAIRMF)
	}

	// Ledger query error propagation.
	wantErr := errors.New("query failed")
	if _, err := NewReporter(failingAlertsLedger{err: wantErr}).GenerateReport(time.Now(), time.Now()); !errors.Is(err, wantErr) {
		t.Errorf("query error = %v", err)
	}
}

func TestCoverage_ReleaseEvidenceBundleErrorPaths(t *testing.T) {
	if _, err := ParseBenchmarkManifest([]byte(`{}`)); err == nil {
		t.Error("expected invalid manifest validation error")
	}

	nanReport := &Report{ComplianceScore: math.NaN()}
	if _, err := NewReleaseEvidenceBundle("v1", "sha", validManifest(), nanReport, nil); err == nil || !strings.Contains(err.Error(), "marshal bundle for digest") {
		t.Errorf("NewReleaseEvidenceBundle digest error = %v", err)
	}

	bundle, err := NewReleaseEvidenceBundle("v1", "sha", validManifest(), &Report{}, []ReleaseGateStatus{{GateName: "gate", Passed: true}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bundle.SerializeJSON(); err != nil {
		t.Fatalf("SerializeJSON: %v", err)
	}
	bundle.ComplianceReport = nanReport
	if err := bundle.AttachManifests(&DoRAManifest{ModelID: "m"}, &SAEManifest{}); err == nil || !strings.Contains(err.Error(), "marshal bundle for digest") {
		t.Errorf("AttachManifests digest error = %v", err)
	}
	if _, err := bundle.computeDigest(); err == nil {
		t.Error("expected computeDigest marshal error")
	}
	if err := bundle.Validate(); err == nil || !strings.Contains(err.Error(), "marshal bundle for digest") {
		t.Errorf("Validate digest error = %v", err)
	}
	if _, err := bundle.SerializeJSON(); err == nil {
		t.Error("expected SerializeJSON validation error")
	}

	// Field-level validation failures.
	bad := *bundle
	bad.ComplianceReport = nil
	bad.Version = ""
	if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "missing version") {
		t.Errorf("missing version = %v", err)
	}
	bad = *bundle
	bad.ComplianceReport = nil
	bad.CommitSHA = ""
	if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "missing commit SHA") {
		t.Errorf("missing commit = %v", err)
	}
	bad = *bundle
	bad.ComplianceReport = nil
	bad.GeneratedAt = time.Time{}
	if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "missing generated_at") {
		t.Errorf("missing timestamp = %v", err)
	}
	bad = *bundle
	bad.ComplianceReport = nil
	bad.Manifest = BenchmarkManifest{}
	if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "bundle manifest invalid") {
		t.Errorf("invalid manifest = %v", err)
	}
}
