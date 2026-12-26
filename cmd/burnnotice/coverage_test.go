package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/spf13/cobra"
)

func writeTempFile(t *testing.T, name, content string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCoverageCmd_SteerInputErrors(t *testing.T) {
	cmd := &cobra.Command{}
	cmd.Flags().String("method", "addition", "")
	cmd.Flags().Float64("strength", 0, "")

	if err := steerCmd.RunE(cmd, []string{"/nonexistent/steer.json"}); err == nil {
		t.Error("expected read error")
	}
	badJSON := writeTempFile(t, "steer.json", "{bad")
	if err := steerCmd.RunE(cmd, []string{badJSON}); err == nil {
		t.Error("expected parse error")
	}
	emptyAct := writeTempFile(t, "steer.json", `{"activation":[],"direction":[1]}`)
	if err := steerCmd.RunE(cmd, []string{emptyAct}); err == nil {
		t.Error("expected required vectors error")
	}
	// Basis vector with mismatched length breaks direction interpolation.
	badBasis := writeTempFile(t, "steer.json", `{"activation":[1,2,3],"direction":[1,0,0],"basis":[[1,2]],"strength":0.7}`)
	if err := steerCmd.RunE(cmd, []string{badBasis}); err == nil {
		t.Error("expected interpolation error")
	}
}

func TestCoverageCmd_EvalInputErrors(t *testing.T) {
	cmd := &cobra.Command{}
	if err := evalCmd.RunE(cmd, []string{"/nonexistent/eval.json"}); err == nil {
		t.Error("expected read error")
	}
	badJSON := writeTempFile(t, "eval.json", `{"positive":`)
	if err := evalCmd.RunE(cmd, []string{badJSON}); err == nil {
		t.Error("expected JSON parse error")
	}
	empty := writeTempFile(t, "eval.json", `{"positive":null,"negative":null}`)
	if err := evalCmd.RunE(cmd, []string{empty}); err == nil {
		t.Error("expected required matrices error")
	}

	// Valid matrices with target_dim <= 0 and mismatched logits.
	badKL := writeTempFile(t, "eval.json", `{"positive":[[1,0],[2,1]],"negative":[[-1,0],[-2,1]],"target_dim":0,"base_logits":[[2,1]],"steer_logits":[[1],[2]]}`)
	if err := evalCmd.RunE(cmd, []string{badKL}); err == nil {
		t.Error("expected batch KL dimension error")
	}

	// Ragged positive and negative rows are rejected before covariance estimation.
	raggedPos := writeTempFile(t, "eval.json", `{"positive":[[1,0],[2]],"negative":[[-1,0],[-2,0]]}`)
	if err := evalCmd.RunE(cmd, []string{raggedPos}); err == nil || !strings.Contains(err.Error(), "inconsistent positive") {
		t.Errorf("expected positive ragged row error, got %v", err)
	}
	raggedNeg := writeTempFile(t, "eval.json", `{"positive":[[1,0],[2,0]],"negative":[[-1,0],[-2]]}`)
	if err := evalCmd.RunE(cmd, []string{raggedNeg}); err == nil || !strings.Contains(err.Error(), "inconsistent negative") {
		t.Errorf("expected negative ragged row error, got %v", err)
	}
}

func TestCoverageCmd_SAEFamilyAndTargetErrors(t *testing.T) {
	for _, fam := range []string{"gemma", "llama", "qwen", "json", "other"} {
		cmd := &cobra.Command{}
		cmd.Flags().String("family", fam, "")
		cmd.Flags().String("config", "", "")
		cmd.Flags().String("align-with", "", "")
		if err := saeCmd.RunE(cmd, []string{"/nonexistent/dict"}); err == nil {
			t.Errorf("expected SAE load error for family %q", fam)
		}
	}

	cmd := &cobra.Command{}
	cmd.Flags().String("family", "", "")
	cmd.Flags().String("config", "", "")
	cmd.Flags().String("align-with", "/nonexistent/target.json", "")
	if err := saeCmd.RunE(cmd, nil); err == nil {
		t.Error("expected target SAE load error")
	}
}

func TestCoverageCmd_PolicyAndLedgerErrors(t *testing.T) {
	pcmd := &cobra.Command{}
	pcmd.Flags().String("prompt", "", "")
	pcmd.Flags().String("tool", "shell", "")
	pcmd.Flags().String("blast-radius", "high", "")
	pcmd.Flags().Float64("deception", 0.9, "")
	pcmd.Flags().String("opa-wasm", "", "")
	pcmd.Flags().String("opa-url", "", "")

	if err := policyCmd.RunE(pcmd, []string{"/nonexistent/policies.yaml"}); err == nil {
		t.Error("expected policy load error")
	}

	validYAML := writeTempFile(t, "policies.yaml", "- name: p1\n  metric: deception\n  threshold: 0.7\n  action: block\n")
	if err := pcmd.Flags().Set("opa-wasm", "/nonexistent/opa.wasm"); err != nil {
		t.Fatal(err)
	}
	if err := policyCmd.RunE(pcmd, []string{validYAML}); err == nil {
		t.Error("expected OPA WASM init error")
	}

	lcmd := &cobra.Command{}
	lcmd.Flags().String("driver", "bogus-driver", "")
	lcmd.Flags().String("dsn", "", "")
	lcmd.Flags().String("export-csv", "", "")
	if err := ledgerCmd.RunE(lcmd, nil); err == nil {
		t.Error("expected unsupported ledger driver error")
	}
	if err := lcmd.Flags().Set("driver", "longbow"); err != nil {
		t.Fatal(err)
	}
	// Valid longbow driver exercises the vector client fallback path with a temp-local DB.
	if err := lcmd.Flags().Set("dsn", filepath.Join(t.TempDir(), "lb.db")); err != nil {
		t.Fatal(err)
	}
	if err := ledgerCmd.RunE(lcmd, nil); err != nil {
		t.Errorf("unexpected longbow ledger error: %v", err)
	}
}

func TestCoverageCmd_ComplianceAndRegistryErrors(t *testing.T) {
	// Compliance with bad output file parent and bad dsn.
	ccmd := &cobra.Command{}
	ccmd.Flags().String("output", "", "")
	ccmd.Flags().String("pdf", filepath.Join(t.TempDir(), "missing-subdir", "report.pdf"), "")
	ccmd.Flags().String("dsn", "", "")
	if err := complianceCmd.RunE(ccmd, nil); err == nil {
		t.Error("expected PDF write error for missing directory")
	}

	if err := ccmd.Flags().Set("pdf", ""); err != nil {
		t.Fatal(err)
	}
	if err := ccmd.Flags().Set("output", "/nonexistent"); err != nil {
		t.Fatal(err)
	}
	// Path whose parent is a regular file fails MkdirAll.
	parentFile := writeTempFile(t, "regular-file", "x")
	if err := ccmd.Flags().Set("output", parentFile); err != nil {
		t.Fatal(err)
	}
	if err := complianceCmd.RunE(ccmd, nil); err == nil {
		t.Error("expected MkdirAll error on regular file")
	}
	if err := ccmd.Flags().Set("output", ""); err != nil {
		t.Fatal(err)
	}
	if err := ccmd.Flags().Set("dsn", "file:/nonexistent_dir_burnnotice/ledger.db?mode=rw"); err != nil {
		t.Fatal(err)
	}
	_ = complianceCmd.RunE(ccmd, nil)

	// Registry scan on a regular file fails.
	rcmd := &cobra.Command{}
	rcmd.Flags().String("filter", "", "")
	rcmd.Flags().String("delete", "", "")
	if err := registryCmd.RunE(rcmd, []string{parentFile}); err == nil {
		t.Error("expected registry scan error on file")
	}

	// Deleting a nonexistent profile ID from an empty registry directory.
	dir := t.TempDir()
	if err := rcmd.Flags().Set("delete", "does-not-exist"); err != nil {
		t.Fatal(err)
	}
	_ = registryCmd.RunE(rcmd, []string{dir})
}

func TestCoverageCmd_RuntimeWASMErrorAndDownloadSuccess(t *testing.T) {
	cmd := &cobra.Command{}
	cmd.Flags().String("wasm", "/nonexistent/model.wasm", "")
	if err := runtimeCmd.RunE(cmd, nil); err == nil {
		t.Error("expected WASM backend error")
	}

	// Local HTTP fixture makes the download command succeed with base-url override.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/models/org/model/tree/main" {
			_, _ = w.Write([]byte(`[{"path":"config.json"}]`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()

	dcmd := &cobra.Command{}
	dcmd.Flags().String("output", t.TempDir(), "")
	dcmd.Flags().String("token", "", "")
	dcmd.Flags().String("include", "*.json", "")
	dcmd.Flags().String("base-url", srv.URL, "")
	if err := downloadCmd.RunE(dcmd, []string{"org/model"}); err != nil {
		t.Errorf("download with base-url fixture failed: %v", err)
	}
}
