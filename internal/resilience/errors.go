// Package resilience provides structured error codes, exponential-backoff retry,
// and circuit-breaker primitives shared by network and runtime clients.
package resilience

import (
	"context"
	"errors"
	"fmt"
)

// Code is a stable machine-readable error code.
type Code string

const (
	CodeNetwork     Code = "NETWORK_ERROR"
	CodeTimeout     Code = "TIMEOUT"
	CodeRateLimited Code = "RATE_LIMITED"
	CodeNotFound    Code = "NOT_FOUND"
	CodeAuth        Code = "AUTH_ERROR"
	CodeValidation  Code = "VALIDATION_ERROR"
	CodeCircuitOpen Code = "CIRCUIT_OPEN"
	CodeUnavailable Code = "SERVICE_UNAVAILABLE"
	CodeConfig      Code = "CONFIG_ERROR"
	CodeRuntime     Code = "RUNTIME_ERROR"
	CodeInternal    Code = "INTERNAL_ERROR"
)

// Error is a structured error carrying a code, operation, message, and recovery suggestion.
type Error struct {
	Code       Code   `json:"code"`
	Op         string `json:"op,omitempty"`
	Message    string `json:"message"`
	Suggestion string `json:"suggestion,omitempty"`
	Err        error  `json:"-"`
}

func (e *Error) Error() string {
	var base string
	switch {
	case e.Err != nil && e.Op != "" && e.Message != "":
		base = fmt.Sprintf("%s: %s: %s: %v", e.Code, e.Op, e.Message, e.Err)
	case e.Err != nil && e.Op != "":
		base = fmt.Sprintf("%s: %s: %v", e.Code, e.Op, e.Err)
	case e.Err != nil:
		base = fmt.Sprintf("%s: %s: %v", e.Code, e.Message, e.Err)
	case e.Op != "":
		base = fmt.Sprintf("%s: %s: %s", e.Code, e.Op, e.Message)
	default:
		base = fmt.Sprintf("%s: %s", e.Code, e.Message)
	}
	if e.Suggestion != "" {
		base += " (suggestion: " + e.Suggestion + ")"
	}
	return base
}

func (e *Error) Unwrap() error { return e.Err }

// New constructs a structured *Error.
func New(code Code, op, message, suggestion string, cause error) *Error {
	return &Error{Code: code, Op: op, Message: message, Suggestion: suggestion, Err: cause}
}

// CodeOf extracts the Code from err, mapping context errors when no typed code is present.
func CodeOf(err error) Code {
	if err == nil {
		return ""
	}
	var ce *Error
	if errors.As(err, &ce) {
		return ce.Code
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return CodeTimeout
	}
	return CodeInternal
}

// CodeForStatus maps an HTTP status code to a structured error Code.
func CodeForStatus(status int) Code {
	switch {
	case status == 401 || status == 403:
		return CodeAuth
	case status == 404:
		return CodeNotFound
	case status == 429:
		return CodeRateLimited
	case status >= 500:
		return CodeUnavailable
	case status >= 400:
		return CodeValidation
	default:
		return CodeNetwork
	}
}
