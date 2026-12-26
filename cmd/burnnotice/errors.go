package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"burnnotice/internal/resilience"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"
)

// cliErrorReport is the machine/human readable representation of a CLI failure.
type cliErrorReport struct {
	Code       string `json:"code"`
	Message    string `json:"message"`
	Op         string `json:"op,omitempty"`
	Suggestion string `json:"suggestion,omitempty"`
	Details    string `json:"details,omitempty"`
}

func lookupFlag(cmd *cobra.Command, name string) *pflag.Flag {
	sets := []*pflag.FlagSet{cmd.Flags(), cmd.InheritedFlags(), cmd.PersistentFlags()}
	for _, fs := range sets {
		if fs == nil {
			continue
		}
		if f := fs.Lookup(name); f != nil {
			return f
		}
	}
	return nil
}

func flagBool(cmd *cobra.Command, name string) bool {
	f := lookupFlag(cmd, name)
	if f == nil {
		return false
	}
	b, err := strconv.ParseBool(f.Value.String())
	return err == nil && b
}

// buildCLIErrorReport converts any error into a coded, actionable report.
func buildCLIErrorReport(err error, verbose bool) cliErrorReport {
	if err == nil {
		return cliErrorReport{}
	}
	code := resilience.CodeOf(err)
	suggestion := ""
	op := ""
	msg := err.Error()

	var ce *resilience.Error
	if errors.As(err, &ce) {
		suggestion = ce.Suggestion
		op = ce.Op
		if idx := strings.Index(msg, " (suggestion: "); idx >= 0 {
			msg = msg[:idx]
		}
	}

	if suggestion == "" || code == resilience.CodeInternal {
		hCode, hSuggest := heuristicErrorAdvice(msg)
		if code == resilience.CodeInternal {
			code = hCode
		}
		if suggestion == "" {
			suggestion = hSuggest
		}
	}

	rep := cliErrorReport{Code: string(code), Message: msg, Op: op, Suggestion: suggestion}
	if verbose {
		rep.Details = errorChainDetails(err)
	}
	return rep
}

func heuristicErrorAdvice(msg string) (resilience.Code, string) {
	low := strings.ToLower(msg)
	switch {
	case strings.Contains(low, "is required") || strings.Contains(low, "required for"):
		return resilience.CodeValidation, "supply required flags/arguments (see 'burnnotice <command> --help')"
	case strings.Contains(low, "no such file") || strings.Contains(low, "not found") || strings.Contains(low, "file not found"):
		return resilience.CodeNotFound, "verify input paths exist (check --dataset, model path, or run 'burnnotice download')"
	case strings.Contains(low, "timeout") || strings.Contains(low, "deadline exceeded"):
		return resilience.CodeTimeout, "increase --timeout and verify network or sidecar reachability"
	case strings.Contains(low, "permission denied"):
		return resilience.CodeValidation, "check read/write permissions on input and output paths"
	case strings.Contains(low, "unmarshal") || strings.Contains(low, "parse"):
		return resilience.CodeValidation, "validate input file syntax and schema (JSON/YAML)"
	case strings.Contains(low, "connection refused") || strings.Contains(low, "network"):
		return resilience.CodeNetwork, "check network connectivity, HF_ENDPOINT / --base-url, or sidecar host"
	default:
		return resilience.CodeInternal, "re-run with --verbose (or -v) for error chain details, or --help to check usage"
	}
}

func errorChainDetails(err error) string {
	parts := []string{err.Error()}
	cur := errors.Unwrap(err)
	for cur != nil {
		parts = append(parts, cur.Error())
		cur = errors.Unwrap(cur)
	}
	return strings.Join(parts, " <- caused by: ")
}

// formatCLIError formats err for terminal or JSON machine consumption.
func formatCLIError(err error, verbose, jsonOut bool) string {
	rep := buildCLIErrorReport(err, verbose)
	if jsonOut {
		b, encErr := json.MarshalIndent(map[string]cliErrorReport{"error": rep}, "", "  ")
		if encErr == nil {
			return string(b)
		}
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "Error [%s]: %s", rep.Code, rep.Message)
	if rep.Suggestion != "" {
		fmt.Fprintf(&sb, "\nSuggestion: %s", rep.Suggestion)
	}
	if verbose && rep.Details != "" {
		fmt.Fprintf(&sb, "\nDetails: %s", rep.Details)
	}
	return sb.String()
}
