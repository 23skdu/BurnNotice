# BurnNotice: Observability Reference

> **Status**: Current
> **Date**: 2026-11-05
> **Version**: 0.8

---

## Overview

BurnNotice exposes two observability backends:

1. **Prometheus** - Pull-based metrics scraping via `/metrics` HTTP handler (66 instruments)
2. **OpenTelemetry (OTel)** - Push-based metric and trace export via OTLP/HTTP to any compatible collector

Both backends emit the same logical signals. Prometheus is enabled by default; OTel is opt-in via environment variables.

```mermaid
flowchart LR
    subgraph Producers["Runtime Producers"]
        ENG["ONNX / WASM / MoE Engine"]
        SCORE["Pooled Scorer & Async Ring"]
        STEER["Steering & KV-Cache GCAD"]
        HALL["SAE Hallucination Detector"]
        LB["Longbow Flight / SQLite Store"]
    end

    subgraph Pipeline["Metrics & Sampling Layer"]
        SAMP["Adaptive Rate Sampler\n(internal/metrics/sampler.go)"]
        REG["Prometheus Registry\n(66 Counters, Gauges, Histograms)"]
    end

    subgraph Exporters["Dual Export Backends"]
        PROM["GET /metrics\n(Prometheus Scraper)"]
        OTEL["OTLP/HTTP Exporters\n(metrics/otel.go, trace.go)"]
        GRAF["Grafana Dashboards\n(grafana/*.json)"]
    end

    ENG --> SAMP
    SCORE --> SAMP
    STEER --> SAMP
    HALL --> SAMP
    LB --> SAMP
    SAMP --> REG
    REG --> PROM --> GRAF
    REG --> OTEL --> GRAF
```

---

## Prometheus Metrics

### Endpoint

The `/metrics` endpoint is registered by `internal/metrics/handler.go` and served on the same port as the web dashboard (default `:8080`):

```bash
curl http://localhost:8080/metrics
```

### Inference, Engine & Research Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `burnnotice_alignment_drift_alerts_total` | CounterVec | `direction`, `layer` | Total number of alignment drift alerts |
| `burnnotice_cross_model_transfer_total` | CounterVec | `source_model`, `target_model`, `direction` | Total number of cross-model direction transfers |
| `burnnotice_cuda_kernel_latency_us` | HistogramVec | `kernel_name` | Latency of C++/CUDA GPU kernel executions in microseconds |
| `burnnotice_latent_separation_ratio` | GaugeVec | `model_id` | Ratio of steered to baseline latent space cluster separation |
| `burnnotice_latent_space_visualizations_total` | CounterVec | `method` | Total number of fine-grained semantic latent space manifolds rendered |
| `burnnotice_llm_classifier_latency_ms` | HistogramVec | `classifier_type` | Latency of the async LLM pre-classifier in milliseconds |
| `burnnotice_moe_expert_activation_total` | CounterVec | `model_id`, `expert_id`, `layer` | Total number of MoE expert activations |
| `burnnotice_vllm_hook_triggers_total` | CounterVec | `model_id` | Total number of times vLLM triggered the steering hook |

---

### Scoring Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `burnnotice_conflict_score_current` | GaugeVec | `model_id`, `session_id` | Current conflict intensity score (0-1) |
| `burnnotice_deception_score_current` | GaugeVec | `model_id`, `session_id` | Current deception risk score (0-1) |
| `burnnotice_heretic_score_current` | GaugeVec | `model_id` | Current composite safety Heretic score |
| `burnnotice_policy_compliance_current` | GaugeVec | `model_id`, `session_id` | Current policy compliance score (0-1) |
| `burnnotice_scoring_duration_seconds` | HistogramVec | `model_id`, `direction` | Duration of scoring operations |
| `burnnotice_scoring_layer_duration_seconds` | HistogramVec | `layer` | Duration of scoring operations per layer or aggregate |
| `burnnotice_truth_score_current` | GaugeVec | `model_id`, `session_id` | Current truth confidence score (0-1) |
| `burnnotice_whitening_detection_duration_seconds` | HistogramVec | `model_id` | Duration of whitening-based policy violation detection |

---

### Crescendo, GCAD, KV-Cache & DoRA Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `burnnotice_crescendo_escalations_total` | CounterVec | `model_id` | Total number of multi-turn crescendo escalations flagged |
| `burnnotice_crescendo_reanchors_total` | CounterVec | `model_id` | Total number of full-prefix KV-cache crescendo context re-anchoring passes executed |
| `burnnotice_crescendo_step_duration_seconds` | Histogram | *(none)* | Duration of CrescendoDetector per-turn analysis steps |
| `burnnotice_dora_hardening_duration_seconds` | Histogram | *(none)* | Duration of DoRA extended-refusal weight-hardening passes |
| `burnnotice_dora_hardening_passes_total` | CounterVec | `model_id`, `status` | Total number of DoRA extended-refusal weight-hardening passes executed |
| `burnnotice_gcad_attenuations_total` | CounterVec | `model_id` | Total number of attention key/value deltas cropped or attenuated by GCAD |
| `burnnotice_gcad_decay_duration_seconds` | Histogram | *(none)* | Duration of GCAD decay and cropping computations |
| `burnnotice_kv_cache_angular_drift_degrees` | GaugeVec | `model_id` | Current cumulative angular drift of KV-cache steering vectors in degrees |
| `burnnotice_kv_cache_reanchor_duration_seconds` | Histogram | *(none)* | Duration of KV-cache / Crescendo full-prefix re-anchor passes |

---

### Steering & Policy Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `burnnotice_activations_processed_total` | CounterVec | `model_id`, `layer` | Total number of activations processed |
| `burnnotice_adversarial_perturbations_total` | CounterVec | `model_id` | Total number of stochastic latent perturbations injected |
| `burnnotice_adversarial_shield_blocked_total` | CounterVec | `attack_type` | Total number of adversarial inputs or gradient probes blocked |
| `burnnotice_alerts_total` | CounterVec | `model_id`, `metric`, `action` | Total number of alerts triggered |
| `burnnotice_cast_evaluations_total` | CounterVec | `model_id`, `decision` | Total number of conditional activation steering evaluations |
| `burnnotice_cot_phase_transitions_total` | CounterVec | `model_id`, `phase` | Total number of chain-of-thought phase transitions detected |
| `burnnotice_hallucination_alerts_total` | CounterVec | `model_id`, `layer` | Total number of hallucination alerts triggered |
| `burnnotice_kill_switch_triggers_total` | CounterVec | `model_id`, `reason` | Total number of kill switch activations |
| `burnnotice_lora_application_total` | CounterVec | `model_id`, `rank` | Total number of LoRA steering applications |
| `burnnotice_policy_violations_total` | CounterVec | `policy_name`, `metric`, `action` | Total number of policy violations detected |
| `burnnotice_steering_dispatch_total` | CounterVec | `method` | Total number of steering commands dispatched by method |
| `burnnotice_steering_interventions_total` | CounterVec | `model_id`, `method`, `layer` | Total number of steering interventions applied |
| `burnnotice_steering_layer_calls_total` | CounterVec | `method` | Total number of per-layer steering method invocations by method |
| `burnnotice_steering_layer_duration_seconds` | HistogramVec | `layer` | Duration of steering interventions per layer |

---

### Profiling, Queue & GPU Memory Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `burnnotice_dataset_pairs_loaded` | GaugeVec | `model_id`, `dataset_path` | Number of contrastive pairs loaded from dataset |
| `burnnotice_direction_extraction_duration_seconds` | HistogramVec | `method`, `model_id` | Duration of direction extraction operations |
| `burnnotice_gpu_memory_used_bytes` | GaugeVec | `device` | Allocated GPU memory in bytes per device |
| `burnnotice_profile_count` | Gauge | *(none)* | Number of loaded model profiles |
| `burnnotice_profile_export_total` | CounterVec | `format` | Total number of profile exports by format |
| `burnnotice_profile_import_total` | CounterVec | `format` | Total number of profile imports by format |
| `burnnotice_profile_job_queue_wait_seconds` | Histogram | *(none)* | Time profiling jobs spend waiting in the manager queue before execution |
| `burnnotice_profile_jobs_active` | Gauge | *(none)* | Number of currently running profiling jobs |
| `burnnotice_profile_jobs_total` | CounterVec | `status` | Total number of profiling jobs by status |
| `burnnotice_profile_queue_depth` | Gauge | *(none)* | Number of profiling jobs currently queued and waiting for a worker |
| `burnnotice_profiling_batches_completed_total` | CounterVec | `model_id` | Total number of profiling batches completed |
| `burnnotice_profiling_job_duration_seconds` | HistogramVec | `model_id`, `status` | Duration of profiling jobs |
| `burnnotice_scheduler_available_memory_bytes` | Gauge | *(none)* | Available GPU memory in bytes tracked by the scheduler |

---

### SAE Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `burnnotice_sae_cross_arch_alignment_cka` | GaugeVec | `source_family`, `target_family` | Linear CKA similarity across aligned SAE dictionary architectures (0-1) |
| `burnnotice_sae_feature_absorption_rate` | GaugeVec | `sae_family` | Fraction of SAE concept directions exhibiting feature absorption (0-1) |
| `burnnotice_sae_feature_extraction_duration_seconds` | HistogramVec | `model_id`, `layer` | Duration of SAE feature extraction operations |
| `burnnotice_sae_reconstruction_error` | HistogramVec | `model_id` | SAE reconstruction L2 error |

---

### Hallucination Detection Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `burnnotice_hallucination_energy_current` | GaugeVec | `model_id`, `layer` | Current hallucination energy score |

---

### Longbow / Vector Store Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `burnnotice_longbow_ingest_duration_seconds` | HistogramVec | `operation` | Duration of Longbow ingestion operations |
| `burnnotice_longbow_search_duration_seconds` | HistogramVec | `k` | Duration of Longbow search operations |

---

### Web Dashboard & SSE Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `burnnotice_active_sessions` | Gauge | *(none)* | Number of currently active monitoring sessions |
| `burnnotice_dashboard_page_views_total` | CounterVec | `page` | Total number of dashboard page views |
| `burnnotice_http_request_duration_seconds` | HistogramVec | `method`, `path`, `status` | Duration of HTTP requests |
| `burnnotice_sse_connections_active` | Gauge | *(none)* | Number of active SSE connections |
| `burnnotice_sse_messages_sent_total` | Counter | *(none)* | Total number of SSE messages sent to clients |

---

## Grafana Dashboard

The `grafana/` directory ships pre-built dashboard JSON files for all metric categories. Import them via:

```bash
# Start the full stack (Prometheus + Grafana + BurnNotice)
docker compose up -d

# Or manually import in Grafana UI:
# Dashboards → Import → Upload JSON file
```

The Prometheus scrape target is configured in `docker-compose.yml` as:

```yaml
- targets: ['burnnotice:8080']
```

---

## OpenTelemetry (OTel) Export

BurnNotice supports OTLP/HTTP metric export via the `internal/metrics/otel.go` module. This is useful for pushing metrics to collectors like OpenTelemetry Collector, Grafana Tempo, or Honeycomb.

### Configuration (Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `BURNNOTICE_OTEL_ENDPOINT` | *(empty - disabled)* | OTLP/HTTP collector endpoint (e.g., `http://otel-collector:4318`) |
| `BURNNOTICE_OTEL_INSECURE` | `false` | Set `true` to disable TLS verification |
| `BURNNOTICE_OTEL_EXPORT_INTERVAL` | `30s` | How often metrics are flushed to the collector |
| `OTEL_SERVICE_NAME` | `burnnotice` | Service name reported to the collector |

If `BURNNOTICE_OTEL_ENDPOINT` is empty, the OTel exporter is a no-op and no network connections are made.

### Initialization

OTel is initialized automatically in `cmd/burnnotice/main.go` using `OTelConfigFromEnv()`:

```go
cfg := metrics.OTelConfigFromEnv()
shutdown, err := metrics.InitOTelExporter(cfg)
if err != nil {
    log.Warn("OTel init failed", "err", err)
}
defer metrics.ShutdownOTel(ctx)
```

### Example: Export to OTel Collector

```bash
# Start an OTel collector on localhost:4318
export BURNNOTICE_OTEL_ENDPOINT=http://localhost:4318
export BURNNOTICE_OTEL_INSECURE=true
export OTEL_SERVICE_NAME=burnnotice-prod

./burnnotice profile ./onnx/model.onnx --dataset ./data/pairs.json
```

### OTel Resource Attributes

The exported resource is tagged with:

```text
service.name = "burnnotice" (or $OTEL_SERVICE_NAME)
```

---

### OpenTelemetry Trace Spans

When `BURNNOTICE_OTEL_ENDPOINT` is set, `InitOTelExporter` initializes both the OTLP/HTTP metric reader and an OTLP/HTTP trace exporter backed by a batching `TracerProvider` (`internal/metrics/trace.go`). Spans are exported to the collector's traces path (`/v1/traces` by default when the endpoint URL has no explicit path).

Steering operations emit the following OpenTelemetry spans (tracer name `burnnotice/internal/steer`):

| Span name | Operation | Key attributes |
|---|---|---|
| `steer.dispatch_layer` | `Dispatcher.Apply` per-layer steering | `layer` |
| `steer.apply_command` | `steer.ApplyCommand` | `method`, `strength` |
| `steer.crescendo.step_turn` | `CrescendoDetector.StepTurn` | `turn_index` |
| `steer.dora.harden_checkpoint` | `ExtendedRefusalFineTuner.HardenCheckpoint` | `model_id` |

Hot-path spans and latency metrics on `Dispatcher.Apply`, `CrescendoDetector.StepTurn`, `Scorer.Score`, `ReAnchor`, and `GCADApplyInto` are sampled via `metrics.HotPathSampler` (default 1 in 100 events, tunable via `SetSampleRate`) to keep per-call heap allocations unchanged.

## Histogram Bucket Design

All latency histograms use exponential buckets tuned to their expected range:

| Category | First Bucket | Factor | Count | Range |
|---|---|---|---|---|
| Scoring, Longbow | 100µs | 2× | 12 | 100µs – 409ms |
| ONNX/WASM forward | 1ms | 2× | 12 | 1ms – 4096ms |
| Direction extraction | 10ms | 2× | 12 | 10ms – 40960ms |
| Profiling jobs | 1s | 2× | 15 | 1s – 32768s |
| CUDA kernels | 1µs | 2× | 12 | 1µs – 4096µs |
| LLM classifier | 10ms | 2× | 10 | 10ms – 10240ms |
