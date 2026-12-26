package metrics

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/exporters/otlp/otlpmetric/otlpmetrichttp"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
)

func TestTraceExporter_ExportsSpansOverOTLP(t *testing.T) {
	var tracePosts atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/traces" {
			tracePosts.Add(1)
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	shutdown, err := InitOTelExporter(&OTelConfig{
		Endpoint:    server.URL,
		Insecure:    true,
		ServiceName: "trace-test",
		Interval:    25 * time.Millisecond,
		Timeout:     2 * time.Second,
	})
	if err != nil {
		t.Fatalf("InitOTelExporter: %v", err)
	}

	tr := otel.Tracer("test-tracer")
	_, span := tr.Start(context.Background(), "test.span")
	span.End()

	if err := shutdown(context.Background()); err != nil {
		t.Fatalf("shutdown: %v", err)
	}
	if tracePosts.Load() == 0 {
		t.Error("expected at least one OTLP trace POST to collector")
	}
}

func TestTraceExporter_InitFailurePathsAndIntervalDefault(t *testing.T) {
	ctx := context.Background()

	// Invalid URL fails url.Parse in buildOTelTracerProvider.
	if _, err := buildOTelTracerProvider(ctx, &OTelConfig{Endpoint: "::bad-url::", Timeout: time.Second}, nil); err == nil {
		t.Error("expected url.Parse error for invalid trace endpoint")
	}

	// Zero Interval uses default 1s batch timeout; exercise real provider construction and shutdown.
	tp, err := buildOTelTracerProvider(ctx, &OTelConfig{
		Endpoint: "http://127.0.0.1:1",
		Insecure: true,
		Interval: 0,
		Timeout:  time.Second,
	}, resource.Default())
	if err != nil {
		t.Fatalf("buildOTelTracerProvider valid config: %v", err)
	}
	if err := tp.Shutdown(ctx); err != nil {
		t.Logf("trace shutdown warning (expected unreachable endpoint ok): %v", err)
	}

	// InitTraceOnly nil config uses env config (set endpoint to empty -> still valid construction with empty host? skip when env empty).
	// Use explicit endpoint so InitTraceOnly builds and returns a provider.
	tp2, err := InitTraceOnly(&OTelConfig{Endpoint: "http://127.0.0.1:1", Insecure: true, Timeout: time.Second, Interval: time.Second, ServiceName: "t"})
	if err != nil {
		t.Fatalf("InitTraceOnly: %v", err)
	}
	_ = tp2.Shutdown(ctx)

	// InitTraceOnly invalid URL error branch.
	if _, err := InitTraceOnly(&OTelConfig{Endpoint: "::bad::", Timeout: time.Second}); err == nil {
		t.Error("expected InitTraceOnly url.Parse error")
	}

	// InitTraceOnly(nil) uses env config.
	t.Setenv(EnvOTelEndpoint, "http://127.0.0.1:1")
	tpNil, err := InitTraceOnly(nil)
	if err != nil {
		t.Fatalf("InitTraceOnly(nil): %v", err)
	}
	_ = tpNil.Shutdown(ctx)

	// InitOTelExporter cleans up metric provider and returns error when trace provider init fails.
	wantErr := errors.New("trace init failed")
	orig := newOTelTracerProvider
	newOTelTracerProvider = func(context.Context, *OTelConfig, *resource.Resource) (*sdktrace.TracerProvider, error) {
		return nil, wantErr
	}
	t.Cleanup(func() { newOTelTracerProvider = orig })

	shutdown, err := InitOTelExporter(&OTelConfig{Endpoint: "http://127.0.0.1:4318", Insecure: true, Timeout: time.Second, Interval: time.Second})
	if err == nil || !errors.Is(err, wantErr) {
		t.Fatalf("expected InitOTelExporter trace init error, got %v", err)
	}
	if shutdown != nil {
		t.Error("expected nil shutdown on trace init failure")
	}

	// InitTraceOnly also surfaces newOTelTracerProvider errors through the seam.
	if _, err := InitTraceOnly(&OTelConfig{Endpoint: "http://127.0.0.1:4318", Timeout: time.Second}); !errors.Is(err, wantErr) {
		t.Errorf("InitTraceOnly seam error = %v", err)
	}
}

func TestExporterConstructorErrors(t *testing.T) {
	ctx := context.Background()
	wantErr := errors.New("exporter constructor failed")

	origMetric := newOTLPMetricExporter
	newOTLPMetricExporter = func(context.Context, ...otlpmetrichttp.Option) (*otlpmetrichttp.Exporter, error) {
		return nil, wantErr
	}
	t.Cleanup(func() { newOTLPMetricExporter = origMetric })
	if _, err := InitOTelExporter(&OTelConfig{Endpoint: "http://localhost:4318", Timeout: time.Second}); !errors.Is(err, wantErr) {
		t.Errorf("metric exporter constructor error = %v", err)
	}
	newOTLPMetricExporter = origMetric

	origTrace := newOTLPTraceExporter
	newOTLPTraceExporter = func(context.Context, ...otlptracehttp.Option) (*otlptrace.Exporter, error) {
		return nil, wantErr
	}
	t.Cleanup(func() { newOTLPTraceExporter = origTrace })
	if _, err := buildOTelTracerProvider(ctx, &OTelConfig{Endpoint: "http://localhost:4318", Timeout: time.Second}, resource.Default()); !errors.Is(err, wantErr) {
		t.Errorf("trace exporter constructor error = %v", err)
	}
}
