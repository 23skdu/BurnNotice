package downloader

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"

	"burnnotice/internal/resilience"
)

const (
	// DefaultHTTPTimeout bounds each HuggingFace HTTP request.
	DefaultHTTPTimeout = 60 * time.Second
	defaultRetryBase   = 200 * time.Millisecond
)

// HuggingFaceDownloader downloads models from the HuggingFace Hub.
type HuggingFaceDownloader struct {
	token       string
	client      *http.Client
	baseURL     string
	maxAttempts int
	backoffBase time.Duration
	breaker     *resilience.CircuitBreaker
}

// NewHuggingFaceDownloader creates a downloader with optional API token.
func NewHuggingFaceDownloader(token string) *HuggingFaceDownloader {
	return &HuggingFaceDownloader{
		token:       token,
		client:      &http.Client{Timeout: DefaultHTTPTimeout},
		baseURL:     "https://huggingface.co",
		maxAttempts: 4, // 1 initial attempt + 3 retries
		backoffBase: defaultRetryBase,
		breaker:     resilience.NewCircuitBreaker(5, 30*time.Second),
	}
}

// WithBaseURL sets a custom base URL (for testing).
func (d *HuggingFaceDownloader) WithBaseURL(url string) *HuggingFaceDownloader {
	d.baseURL = url
	return d
}

// WithRetries configures the number of additional retry attempts on transient failures.
func (d *HuggingFaceDownloader) WithRetries(n int) *HuggingFaceDownloader {
	if n < 0 {
		n = 0
	}
	d.maxAttempts = n + 1
	return d
}

// WithTimeout sets the per-request HTTP timeout in seconds (or duration directly).
func (d *HuggingFaceDownloader) WithTimeout(timeout time.Duration) *HuggingFaceDownloader {
	if d.client == nil {
		d.client = &http.Client{}
	}
	d.client.Timeout = timeout
	return d
}

// WithBackoff sets the base backoff interval for exponential backoff retries.
func (d *HuggingFaceDownloader) WithBackoff(backoff time.Duration) *HuggingFaceDownloader {
	d.backoffBase = backoff
	return d
}

// BreakerState exposes the circuit breaker state for diagnostics.
func (d *HuggingFaceDownloader) BreakerState() resilience.CircuitState {
	return d.breaker.State()
}

// Download fetches all model files matching the include pattern.
func (d *HuggingFaceDownloader) Download(modelID, outputDir string, includePatterns []string) error {
	files, err := d.listModelFiles(modelID)
	if err != nil {
		return fmt.Errorf("list model files: %w", err)
	}

	var wg sync.WaitGroup
	errCh := make(chan error, len(files))

	for _, file := range files {
		if !shouldDownload(file.Path, includePatterns) {
			continue
		}

		wg.Add(1)
		go func(f string) {
			defer wg.Done()
			if err := d.downloadFile(modelID, f, outputDir); err != nil {
				errCh <- fmt.Errorf("download %s: %w", f, err)
			}
		}(file.Path)
	}

	wg.Wait()
	close(errCh)

	var firstErr error
	for err := range errCh {
		if firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

type hfFile struct {
	Path string `json:"path"`
}

func isRetryableNetworkErr(err error) bool {
	switch resilience.CodeOf(err) {
	case resilience.CodeNetwork, resilience.CodeUnavailable, resilience.CodeTimeout, resilience.CodeRateLimited:
		return true
	default:
		return false
	}
}

func suggestionForCode(code resilience.Code) string {
	switch code {
	case resilience.CodeAuth:
		return "authenticate with a valid HuggingFace token via --token or HF_TOKEN"
	case resilience.CodeNotFound:
		return "verify the model repository ID and file path exist on HuggingFace Hub"
	case resilience.CodeRateLimited:
		return "reduce concurrent downloads or retry after the rate-limit window"
	case resilience.CodeTimeout:
		return "increase --timeout or check network connectivity to the Hub"
	case resilience.CodeCircuitOpen:
		return "remote Hub is failing repeatedly; wait for circuit recovery before retrying"
	default:
		return "check network connectivity and HF_ENDPOINT / base URL configuration"
	}
}

func (d *HuggingFaceDownloader) listModelFiles(modelID string) ([]hfFile, error) {
	if !d.breaker.Allow() {
		return nil, resilience.New(resilience.CodeCircuitOpen, "list_model_files", "circuit breaker open", suggestionForCode(resilience.CodeCircuitOpen), nil)
	}

	url := d.baseURL + "/api/models/" + modelID + "/tree/main"
	var files []hfFile

	err := resilience.Do(context.Background(), d.maxAttempts, d.backoffBase, isRetryableNetworkErr, func() error {
		req, err := http.NewRequest("GET", url, nil)
		if err != nil {
			return resilience.New(resilience.CodeValidation, "list_model_files", "build request", suggestionForCode(resilience.CodeValidation), err)
		}
		if d.token != "" {
			req.Header.Set("Authorization", "Bearer "+d.token)
		}

		resp, err := d.client.Do(req)
		if err != nil {
			code := resilience.CodeNetwork
			if errors.Is(err, context.DeadlineExceeded) {
				code = resilience.CodeTimeout
			}
			return resilience.New(code, "list_model_files", "HTTP request failed", suggestionForCode(code), err)
		}
		defer func() { _ = resp.Body.Close() }()

		if resp.StatusCode != http.StatusOK {
			code := resilience.CodeForStatus(resp.StatusCode)
			return resilience.New(code, "list_model_files", fmt.Sprintf("API returned %d", resp.StatusCode), suggestionForCode(code), nil)
		}

		var decoded []hfFile
		if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
			return resilience.New(resilience.CodeValidation, "list_model_files", "decode API response", "verify the Hub API response format", err)
		}
		files = decoded
		return nil
	})
	if err != nil {
		d.breaker.RecordFailure()
		return nil, err
	}
	d.breaker.RecordSuccess()
	return files, nil
}

func (d *HuggingFaceDownloader) downloadFile(modelID, filePath, outputDir string) error {
	if !d.breaker.Allow() {
		return resilience.New(resilience.CodeCircuitOpen, "download_file", "circuit breaker open", suggestionForCode(resilience.CodeCircuitOpen), nil)
	}

	err := resilience.Do(context.Background(), d.maxAttempts, d.backoffBase, isRetryableNetworkErr, func() error {
		return d.fetchFileOnce(modelID, filePath, outputDir)
	})
	if err != nil {
		d.breaker.RecordFailure()
		return err
	}
	d.breaker.RecordSuccess()
	return nil
}

func (d *HuggingFaceDownloader) fetchFileOnce(modelID, filePath, outputDir string) error {
	url := d.baseURL + "/" + modelID + "/resolve/main/" + filePath
	dest := filepath.Join(outputDir, filePath)

	if err := os.MkdirAll(filepath.Dir(dest), 0750); err != nil {
		return resilience.New(resilience.CodeValidation, "download_file", "create output directory", "check output directory permissions", err)
	}

	var startOffset int64
	if info, err := os.Stat(dest); err == nil {
		startOffset = info.Size()
	}

	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return resilience.New(resilience.CodeValidation, "download_file", "build request", "check model ID and base URL", err)
	}
	if d.token != "" {
		req.Header.Set("Authorization", "Bearer "+d.token)
	}
	if startOffset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", startOffset))
	}

	resp, err := d.client.Do(req)
	if err != nil {
		code := resilience.CodeNetwork
		if errors.Is(err, context.DeadlineExceeded) {
			code = resilience.CodeTimeout
		}
		return resilience.New(code, "download_file", "HTTP request failed", suggestionForCode(code), err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
		code := resilience.CodeForStatus(resp.StatusCode)
		return resilience.New(code, "download_file", fmt.Sprintf("download returned %d", resp.StatusCode), suggestionForCode(code), nil)
	}

	flags := os.O_CREATE | os.O_WRONLY | os.O_APPEND
	if startOffset > 0 && resp.StatusCode != http.StatusPartialContent {
		// Server ignored our Range request: restart the file cleanly instead of duplicating bytes.
		flags = os.O_CREATE | os.O_WRONLY | os.O_TRUNC
	}

	// #nosec G304 -- output dir is controlled by CLI flag
	out, err := os.OpenFile(dest, flags, 0600)
	if err != nil {
		return resilience.New(resilience.CodeValidation, "download_file", "open destination file", "check destination path permissions and type", err)
	}

	_, copyErr := io.Copy(out, resp.Body)
	closeErr := closeDestFile(out)
	if copyErr != nil {
		return resilience.New(resilience.CodeNetwork, "download_file", "write download stream", suggestionForCode(resilience.CodeNetwork), copyErr)
	}
	if closeErr != nil {
		return resilience.New(resilience.CodeValidation, "download_file", "close destination file", "check disk space", closeErr)
	}
	return nil
}

var closeDestFile = func(f *os.File) error { return f.Close() }

func shouldDownload(path string, patterns []string) bool {
	if len(patterns) == 0 {
		patterns = []string{".safetensors", ".bin", ".json", ".model"}
	}
	ext := filepath.Ext(path)
	for _, p := range patterns {
		match := p
		// Support both glob ("*.safetensors") and extension (".safetensors") formats
		if len(match) > 0 && match[0] == '*' {
			match = match[1:]
		}
		if ext == match {
			return true
		}
	}
	return false
}
