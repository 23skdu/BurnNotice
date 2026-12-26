package downloader

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"burnnotice/internal/resilience"
)

func TestResilience_DownloaderOptions(t *testing.T) {
	d := NewHuggingFaceDownloader("tok").
		WithRetries(-5).
		WithTimeout(2 * time.Second).
		WithBackoff(time.Millisecond)
	if d.maxAttempts != 1 || d.client.Timeout != 2*time.Second || d.breaker.State() != resilience.StateClosed {
		t.Errorf("options mismatch: %+v", d)
	}
	d.WithRetries(2)
	if d.maxAttempts != 3 || d.BreakerState() != resilience.StateClosed {
		t.Errorf("WithRetries(2) maxAttempts = %d", d.maxAttempts)
	}
	d.client = nil
	d.WithTimeout(3 * time.Second)
	if d.client == nil || d.client.Timeout != 3*time.Second {
		t.Error("WithTimeout should recreate nil http client")
	}
}

func TestResilience_ListFilesRetryAndCircuitBreaker(t *testing.T) {
	// 503 twice then success: retry loop recovers and breaker closes.
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := hits.Add(1)
		if n <= 2 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		_, _ = w.Write([]byte(`[{"path":"config.json"}]`))
	}))
	defer srv.Close()

	d := NewHuggingFaceDownloader("").WithBaseURL(srv.URL).WithRetries(3).WithBackoff(time.Millisecond)
	files, err := d.listModelFiles("model")
	if err != nil || len(files) != 1 {
		t.Fatalf("expected recovery after retries, files=%v err=%v", files, err)
	}
	if hits.Load() != 3 || d.BreakerState() != resilience.StateClosed {
		t.Errorf("hits=%d breaker=%v", hits.Load(), d.BreakerState())
	}

	// Trip circuit breaker with persistent 503s, then verify circuit-open fast rejection.
	hits.Store(0)
	srv503 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer srv503.Close()

	d503 := NewHuggingFaceDownloader("").WithBaseURL(srv503.URL).WithRetries(0)
	for i := 0; i < 5; i++ {
		if _, err := d503.listModelFiles("model"); err == nil {
			t.Fatal("expected 503 failure")
		}
	}
	if d503.BreakerState() != resilience.StateOpen {
		t.Fatalf("expected breaker open after 5 failures, got %v", d503.BreakerState())
	}
	before := hits.Load()
	_, err = d503.listModelFiles("model")
	if resilience.CodeOf(err) != resilience.CodeCircuitOpen {
		t.Errorf("expected CodeCircuitOpen error, got %v", err)
	}
	if err := d503.downloadFile("model", "f.json", t.TempDir()); err == nil || resilience.CodeOf(err) != resilience.CodeCircuitOpen {
		t.Errorf("downloadFile circuit-open error = %v", err)
	}
	if hits.Load() != before {
		t.Error("open breaker should not issue HTTP requests")
	}
}

func TestResilience_ListFilesStatusAndDecodeErrors(t *testing.T) {
	cases := []struct {
		status int
		code   resilience.Code
	}{
		{http.StatusUnauthorized, resilience.CodeAuth},
		{http.StatusForbidden, resilience.CodeAuth},
		{http.StatusNotFound, resilience.CodeNotFound},
		{http.StatusBadRequest, resilience.CodeValidation},
		{http.StatusTooManyRequests, resilience.CodeRateLimited},
	}
	for _, tc := range cases {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(tc.status)
		}))
		d := NewHuggingFaceDownloader("").WithBaseURL(srv.URL).WithRetries(1).WithBackoff(time.Millisecond)
		_, err := d.listModelFiles("m")
		srv.Close()
		if resilience.CodeOf(err) != tc.code {
			t.Errorf("status %d code = %v, want %v", tc.status, resilience.CodeOf(err), tc.code)
		}
	}

	// Invalid JSON response.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("not-json"))
	}))
	defer srv.Close()
	d := NewHuggingFaceDownloader("").WithBaseURL(srv.URL).WithRetries(3)
	if _, err := d.listModelFiles("m"); resilience.CodeOf(err) != resilience.CodeValidation {
		t.Errorf("decode error code = %v", resilience.CodeOf(err))
	}

	// Timeout classification via RoundTripper returning DeadlineExceeded.
	dt := NewHuggingFaceDownloader("")
	dt.client = &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return nil, context.DeadlineExceeded
	})}
	dt.WithRetries(1).WithBackoff(time.Millisecond)
	if _, err := dt.listModelFiles("m"); resilience.CodeOf(err) != resilience.CodeTimeout {
		t.Errorf("timeout error code = %v", resilience.CodeOf(err))
	}
	if err := dt.downloadFile("m", "a.json", t.TempDir()); resilience.CodeOf(err) != resilience.CodeTimeout {
		t.Errorf("downloadFile timeout code = %v", resilience.CodeOf(err))
	}

	// NewRequest construction errors (control character in model ID).
	bad := NewHuggingFaceDownloader("").WithRetries(0)
	if _, err := bad.listModelFiles("bad\nmodel"); resilience.CodeOf(err) != resilience.CodeValidation {
		t.Errorf("listModelFiles bad URL error = %v", err)
	}
	if err := bad.downloadFile("bad\nmodel", "a.json", t.TempDir()); resilience.CodeOf(err) != resilience.CodeValidation {
		t.Errorf("downloadFile bad URL error = %v", err)
	}
}

func TestResilience_DownloadRetryResumeAndFileErrors(t *testing.T) {
	// Truncated body on first attempt, 206 resume on second attempt from updated offset.
	full := "0123456789"
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		if n == 1 {
			w.Header().Set("Content-Length", "10")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("0123"))
			return
		}
		if r.Header.Get("Range") != "bytes=4-" {
			t.Errorf("expected resume Range bytes=4-, got %q", r.Header.Get("Range"))
		}
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write([]byte("456789"))
	}))
	defer srv.Close()

	dir := t.TempDir()
	d := NewHuggingFaceDownloader("").WithBaseURL(srv.URL).WithRetries(2).WithBackoff(time.Millisecond)
	if err := d.downloadFile("m", "weights.bin", dir); err != nil {
		t.Fatalf("downloadFile resume after failure: %v", err)
	}
	got, _ := os.ReadFile(filepath.Join(dir, "weights.bin"))
	if string(got) != full {
		t.Errorf("file content = %q, want %q", got, full)
	}

	// Server ignores Range (returns 200): file is overwritten cleanly without duplicate prefix.
	srv200 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("fresh"))
	}))
	defer srv200.Close()
	dir2 := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir2, "a.json"), []byte("stale-prefix"), 0600)
	d2 := NewHuggingFaceDownloader("").WithBaseURL(srv200.URL).WithRetries(0)
	if err := d2.downloadFile("m", "a.json", dir2); err != nil {
		t.Fatal(err)
	}
	got2, _ := os.ReadFile(filepath.Join(dir2, "a.json"))
	if string(got2) != "fresh" {
		t.Errorf("expected truncated fresh content, got %q", got2)
	}

	// Non-retryable 404 and MkdirAll failure and os.OpenFile failure.
	srv404 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv404.Close()
	d404 := NewHuggingFaceDownloader("").WithBaseURL(srv404.URL).WithRetries(2).WithBackoff(time.Millisecond)
	if err := d404.downloadFile("m", "missing.json", t.TempDir()); resilience.CodeOf(err) != resilience.CodeNotFound {
		t.Errorf("expected CodeNotFound, got %v", err)
	}

	blocker := filepath.Join(t.TempDir(), "regular")
	_ = os.WriteFile(blocker, []byte("x"), 0600)
	srvOK := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("data"))
	}))
	defer srvOK.Close()
	dOK := NewHuggingFaceDownloader("").WithBaseURL(srvOK.URL)
	if err := dOK.downloadFile("m", "a.json", blocker); resilience.CodeOf(err) != resilience.CodeValidation {
		t.Errorf("expected MkdirAll validation error, got %v", err)
	}
	// Existing directory at destination path makes OpenFile fail (non-retryable).
	dir3 := t.TempDir()
	_ = os.Mkdir(filepath.Join(dir3, "dirfile.json"), 0700)
	err := dOK.downloadFile("m", "dirfile.json", dir3)
	if err == nil || !strings.Contains(err.Error(), "open destination file") {
		t.Errorf("expected open destination error, got %v", err)
	}

	// Close failure path via seam.
	origClose := closeDestFile
	closeDestFile = func(*os.File) error { return os.ErrInvalid }
	t.Cleanup(func() { closeDestFile = origClose })
	if err := dOK.downloadFile("m", "closefail.json", t.TempDir()); err == nil || !strings.Contains(err.Error(), "close destination file") {
		t.Errorf("expected close destination error, got %v", err)
	}
	closeDestFile = origClose
}
