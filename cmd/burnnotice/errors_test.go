package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"burnnotice/internal/resilience"

	"github.com/spf13/cobra"
)

func TestCLIErrorReport_TypedAndHeuristicCodes(t *testing.T) {
	// Typed resilience error with suggestion strips trailing suggestion from message.
	inner := errors.New("dial tcp: connection refused")
	typed := resilience.New(resilience.CodeNetwork, "http.get", "request failed", "check network", inner)
	rep := buildCLIErrorReport(typed, true)
	if rep.Code != string(resilience.CodeNetwork) || rep.Suggestion != "check network" || rep.Op != "http.get" {
		t.Errorf("typed report = %+v", rep)
	}
	if strings.Contains(rep.Message, "(suggestion:") || rep.Details == "" || !strings.Contains(rep.Details, "dial tcp") {
		t.Errorf("expected clean message and verbose details, got %+v", rep)
	}

	// Context deadline exceeded maps to TIMEOUT.
	if got := buildCLIErrorReport(context.DeadlineExceeded, false); got.Code != string(resilience.CodeTimeout) {
		t.Errorf("deadline report = %+v", got)
	}

	// Typed error without suggestion gets heuristic fallback.
	typedNoSug := resilience.New(resilience.CodeUnavailable, "op", "sidecar unavailable", "", nil)
	r2 := buildCLIErrorReport(typedNoSug, false)
	if r2.Code != string(resilience.CodeUnavailable) || r2.Suggestion == "" || r2.Details != "" {
		t.Errorf("typed-no-suggestion report = %+v", r2)
	}

	cases := []struct {
		msg  string
		code resilience.Code
	}{
		{"--dataset is required", resilience.CodeValidation},
		{"open x: no such file or directory", resilience.CodeNotFound},
		{"HTTP timeout exceeded", resilience.CodeTimeout},
		{"open /root/x: permission denied", resilience.CodeValidation},
		{"json: cannot unmarshal string", resilience.CodeValidation},
		{"dial tcp: connection refused", resilience.CodeNetwork},
		{"mysterious failure", resilience.CodeInternal},
	}
	for _, tc := range cases {
		got := buildCLIErrorReport(errors.New(tc.msg), false)
		if got.Code != string(tc.code) || got.Suggestion == "" {
			t.Errorf("heuristic(%q) = %+v, want code %s", tc.msg, got, tc.code)
		}
	}
	if got := buildCLIErrorReport(nil, false); got.Code != "" {
		t.Errorf("nil error report = %+v", got)
	}
}

func TestCLIError_FormattingAndFlags(t *testing.T) {
	nested := fmtWrap("outer", fmtWrap("middle", errors.New("root cause")))
	txt := formatCLIError(nested, true, false)
	if !strings.Contains(txt, "Suggestion:") || !strings.Contains(txt, "Details:") || !strings.Contains(txt, "root cause") {
		t.Errorf("verbose text error = %s", txt)
	}
	txtPlain := formatCLIError(nested, false, false)
	if strings.Contains(txtPlain, "Details:") {
		t.Errorf("non-verbose text should omit details: %s", txtPlain)
	}

	js := formatCLIError(nested, true, true)
	var parsed map[string]cliErrorReport
	if err := json.Unmarshal([]byte(js), &parsed); err != nil {
		t.Fatalf("JSON error output invalid: %v (%s)", err, js)
	}
	if parsed["error"].Code == "" || parsed["error"].Details == "" {
		t.Errorf("unexpected JSON error payload: %s", js)
	}
	jsNonVerbose := formatCLIError(nested, false, true)
	if strings.Contains(jsNonVerbose, `"details":`) {
		t.Errorf("non-verbose JSON should omit details field: %s", jsNonVerbose)
	}

	// Flag lookup helpers across local, inherited, and persistent flag sets.
	local := &cobra.Command{Use: "local"}
	local.Flags().Bool("json", true, "")
	if !flagBool(local, "json") {
		t.Error("expected local json flag true")
	}
	if flagBool(local, "missing-flag") {
		t.Error("missing flag should be false")
	}
	local.Flags().String("str", "not-bool", "")
	if flagBool(local, "str") {
		t.Error("non-boolean flag value should return false")
	}

	parent := &cobra.Command{Use: "parent"}
	parent.PersistentFlags().Bool("verbose", true, "")
	child := &cobra.Command{Use: "child"}
	parent.AddCommand(child)
	child.SetArgs(nil)
	// Trigger inherited flag merge via Execute on parent with child arg.
	buf := &bytes.Buffer{}
	parent.SetOut(buf)
	parent.SetErr(buf)
	parent.SetArgs([]string{"child"})
	if err := parent.Execute(); err != nil {
		t.Fatal(err)
	}
	if !flagBool(child, "verbose") {
		t.Error("expected inherited persistent verbose flag true")
	}
	_ = lookupFlag(child, "verbose")
}

func fmtWrap(msg string, err error) error { return errors.Join(errors.New(msg), err) }

func TestCLI_JSONOutputAndDownloadFlags(t *testing.T) {
	rootCmd.SetOut(&bytes.Buffer{})
	rootCmd.SetErr(&bytes.Buffer{})

	// --version prints the release version metadata via Cobra's version template.
	var verOut bytes.Buffer
	rootCmd.SetOut(&verOut)
	rootCmd.SetArgs([]string{"--version"})
	if err := executeRoot(); err != nil {
		t.Fatalf("--version failed: %v", err)
	}
	if !strings.Contains(verOut.String(), "0.9.3") {
		t.Errorf("--version output = %q", verOut.String())
	}

	// Validate with --json produces clean JSON to command writer.
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.onnx")
	raw, err := createDummyONNXModelForCLI(16)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(modelPath, raw, 0644); err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	rootCmd.SetOut(&out)
	validateCmd.SetOut(&out)
	t.Cleanup(func() { validateCmd.SetOut(nil); rootCmd.SetOut(&bytes.Buffer{}) })

	rootCmd.SetArgs([]string{"validate", modelPath, "--hidden-dim", "16", "--json"})
	if err := executeRoot(); err != nil {
		t.Fatalf("validate --json failed: %v", err)
	}
	var vres map[string]any
	if err := json.Unmarshal(out.Bytes(), &vres); err != nil {
		t.Fatalf("validate --json output not valid JSON: %v (%s)", err, out.String())
	}
	if vres["ok"] != true || vres["output_elements"].(float64) != 80 {
		t.Errorf("validate JSON = %v", vres)
	}

	// Validate with nonexistent intermediate layer returns error.
	out.Reset()
	rootCmd.SetArgs([]string{"validate", modelPath, "--hidden-dim", "16", "--layer", "nonexistent-layer"})
	if err := executeRoot(); err == nil || !strings.Contains(err.Error(), "get intermediate") {
		t.Errorf("expected intermediate layer error, got %v", err)
	}

	// Aggregate --json on empty dir and non-empty dir.
	out.Reset()
	emptyDir := t.TempDir()
	rootCmd.SetArgs([]string{"aggregate", emptyDir, "--json"})
	if err := executeRoot(); err != nil {
		t.Fatal(err)
	}
	var emptyAgg map[string]any
	if err := json.Unmarshal(out.Bytes(), &emptyAgg); err != nil || emptyAgg["total_reports"].(float64) != 0 {
		t.Errorf("empty aggregate JSON = %v err=%v", emptyAgg, err)
	}

	reportDir := t.TempDir()
	reportJSON := `{"model_architecture":"llama","model_size":"7B","steering_method":"whitened_svd","refusal_rate":0.05,"kl_divergence":0.12,"capability_retention":0.98,"hardware":"cuda","timestamp":1234567890,"version":1}`
	if err := os.WriteFile(filepath.Join(reportDir, "telemetry_1.json"), []byte(reportJSON), 0600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	rootCmd.SetArgs([]string{"aggregate", reportDir, "--json"})
	if err := executeRoot(); err != nil {
		t.Fatal(err)
	}
	var fullAgg map[string]any
	if err := json.Unmarshal(out.Bytes(), &fullAgg); err != nil || fullAgg["total_reports"].(float64) != 1 {
		t.Errorf("full aggregate JSON = %v err=%v", fullAgg, err)
	}
}
