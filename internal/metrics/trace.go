package metrics

import (
	"context"
	"net/url"
	"time"

	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.30.0"
)

var (
	newOTelTracerProvider = buildOTelTracerProvider
	newOTLPTraceExporter  = otlptracehttp.New
)

// buildOTelTracerProvider constructs an OTLP/HTTP span exporter and batching TracerProvider.
func buildOTelTracerProvider(ctx context.Context, cfg *OTelConfig, res *resource.Resource) (*sdktrace.TracerProvider, error) {
	parsedURL, err := url.Parse(cfg.Endpoint)
	if err != nil {
		return nil, err
	}

	opts := []otlptracehttp.Option{
		otlptracehttp.WithEndpoint(parsedURL.Host),
	}
	if cfg.Insecure {
		opts = append(opts, otlptracehttp.WithInsecure())
	}
	if parsedURL.Path != "" && parsedURL.Path != "/" {
		// OTLP traces path defaults to /v1/traces when only a host is supplied.
		opts = append(opts, otlptracehttp.WithURLPath(parsedURL.Path))
	}
	if cfg.Timeout > 0 {
		opts = append(opts, otlptracehttp.WithTimeout(cfg.Timeout))
	}

	exporter, err := newOTLPTraceExporter(ctx, opts...)
	if err != nil {
		return nil, err
	}

	batchTimeout := cfg.Interval
	if batchTimeout <= 0 {
		batchTimeout = time.Second
	}

	return sdktrace.NewTracerProvider(
		sdktrace.WithResource(res),
		sdktrace.WithBatcher(exporter, sdktrace.WithBatchTimeout(batchTimeout)),
	), nil
}

// InitTraceOnly starts an OTLP trace-only TracerProvider for tests and trace-focused setups.
func InitTraceOnly(cfg *OTelConfig) (*sdktrace.TracerProvider, error) {
	if cfg == nil {
		cfg = OTelConfigFromEnv()
	}
	ctx, cancel := context.WithTimeout(context.Background(), cfg.Timeout)
	defer cancel()
	res, err := resource.New(ctx,
		resource.WithAttributes(semconv.ServiceName(cfg.ServiceName)),
	)
	if err != nil {
		return nil, err
	}
	return newOTelTracerProvider(ctx, cfg, res)
}
