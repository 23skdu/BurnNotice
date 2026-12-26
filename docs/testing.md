# BurnNotice Test Suite, Quality Gates & Security Reference

BurnNotice employs a rigorous testing suite, deterministic oracle gates, property-based accuracy invariants, fuzzing across all packages, and static analysis to ensure mathematical precision, thread safety, and zero security vulnerabilities.

---

## 1. Testing Strategy

The test suite prioritizes 90%+ statement coverage across core packages, deterministic golden/oracle verification (`-count=2`), numerical-stability invariants (`NaN`/`Inf`/degenerate covariance), and offline validation of external formats (ONNX models, Safetensors, and Gemma Scope NPZ archives).

```mermaid
flowchart LR
    subgraph Static["Static & Security Gates"]
        FMT["gofmt -s -l ."]
        VET["go vet ./...\n+ Cross-Platform Vet"]
        LINT["golangci-lint\n(0 issues)"]
        SEC["gosec + govulncheck\n(0 vulnerabilities)"]
    end

    subgraph Dynamic["Unit, Race & Fuzz Matrix"]
        UNIT["Unit Suite\n(>=90% internal, >=85% cmd)"]
        RACE["Concurrent Race Detector\n(go test -race ./...)"]
        FUZZ["97 Native Fuzz Targets\n(33 Packages)"]
    end

    subgraph Invariants["Mathematical & Release Gates"]
        ACC["make accuracy-gate\n(CKA, KL, Calibration, Stability)"]
        ORA["make oracle-gate\n(-count=2 Golden Fixtures)"]
        EVID["make release-evidence\n(Manifest + SHA256SUMS)"]
    end

    FMT --> VET --> LINT --> SEC --> UNIT --> RACE --> FUZZ --> ACC --> ORA --> EVID
```

### Programmatically Generated Mock Objects

To allow fully offline and lightweight testing without massive model files, the test suite generates minimal, mathematically valid mock inputs:

1. **Dynamic ONNX Models**: Built programmatically using `google.golang.org/protobuf` and `onnxpb`, with both native ORT execution and a pure-Go ONNX protobuf graph interpreter fallback (`internal/engine/onnx.go`).
2. **NumPy v1/v2 NPY Arrays**: Generates raw byte buffers with Python-style dictionary descriptors (`shape`, `descr`, `fortran_order`) to validate the SAE parser.
3. **NPZ Zip Archives**: Packages mock `.npy` files inside a zip writer to test `LoadGemmaScope` without external binary assets.

---

## 2. Package Coverage Summary

All core packages meet or exceed the 90% statement coverage target:

| Package | Coverage | Key Verified Invariants & Paths |
|---|---|---|
| `internal/agent` | **98.9%** | LangChain/CrewAI/MCP middleware interception, multi-agent governor, SDK hooks |
| `internal/analysis` | **93.2%** | Cached Thin SVD latent projection, worker-pool ConceptCone, CKA invariants, KL bounds, Ouroboros |
| `internal/checkpoint` | **100.0%** | Atomic checkpoint save/load and corruption recovery |
| `internal/compliance` | **94.2%** | Approval workflows, PDF compliance reports, `BenchmarkManifest`, `ReleaseEvidenceBundle` |
| `internal/datasets` | **95.2%** | Contrastive dataset loading and validation |
| `internal/engine` | **92.4%** | Multi-expert MoE offset extraction, softmax top-k routing, ONNX session & pure-Go fallback |
| `internal/engine/native` | **100.0%** | SIMD/CGO kernel dispatch and fallbacks |
| `internal/extract` | **92.3%** | DIM, PCA, RDO, INLP, whitened SVD, cross-layer transfer, NaN/Inf resilience |
| `internal/hallucination` | **100.0%** | SAE-energy rolling window calibration, spike detection trajectories, risk thresholds |
| `internal/ledger` | **96.0%** | SQLite WAL & Longbow alert persistence and querying |
| `internal/longbow` | **92.1%** | Arrow Flight vector client, automatic SQLite/in-memory fallback, concurrent race safety |
| `internal/math` | **96.6%** | Winsorization, Bessel/Ledoit-Wolf shrinkage covariance, ZCA whitening, ridge projection |
| `internal/memory` | **100.0%** | Pooled activation buffer reuse and capacity bounds |
| `internal/metrics` | **96.3%** | Prometheus `/metrics` handler, OTel exporter configuration, adaptive sampler |
| `internal/policy` | **90.1%** | Policy evaluation engine, OPA WASM/HTTP/compound evaluator (`OPAEvaluator`), dynamic drift threshold calibration, semantic gater, killswitch |
| `internal/policydetect` | **98.1%** | Whitened Mahalanobis policy violation detection |
| `internal/profile` | **98.1%** | Architecture auto-detection, threshold calibration, drift detection, version manager |
| `internal/profiler` | **90.4%** | Progressive and distributed activation profiling |
| `internal/sae` | **92.7%** | Gemma Scope NPZ/NPY loader, Top-K sparse autoencoder encode/decode |
| `internal/scheduler` | **100.0%** | Priority job preemption and concurrent worker scheduling |
| `internal/scoring` | **92.8%** | Zero-copy direction scoring, pooled async ring-buffer bypass, temporal aggregation, oracle fixtures |
| `internal/steer` | **93.3%** | MPOA, biprojection, CAST, in-place GCAD KV-cache decay, LoRA rank-1 updates, coherence |
| `internal/telemetry` | **94.4%** | Batched telemetry aggregation, retry/fallback storage, concurrent race safety |
| `internal/tokenizer` | **100.0%** | Word-hash and byte-level tokenizers |
| `internal/wasm` | **92.1%** | Wazero WebAssembly sandbox execution and float32 tensor marshaling |
| `internal/web` | **90.3%** | Dashboard HTTP handlers, SSE streaming, SVG manifold rendering |
| `cmd/dashboard` | **90.9%** | Dashboard server lifecycle and routing |

---

## 3. Fuzz Testing (97 Targets Across 33 Packages)

Every package in `internal/` and `cmd/` (excluding generated protobuf/template-only packages) includes native Go `Fuzz*` targets runnable via `make test-fuzz`:

| Package | Fuzz Targets |
|---|---|
| `cmd/burnnotice` | `FuzzParseModelSize` |
| `cmd/dashboard` | `FuzzDashboardHandler` |
| `internal/agent` | `FuzzMiddlewareInterceptAndBlock`, `FuzzMultiAgentGovernor` |
| `internal/analysis` | `FuzzAlignmentImprintDetector`, `FuzzCKA`, `FuzzConceptConeAnalyzer`, `FuzzKL`, `FuzzProjectLatentSpace` |
| `internal/checkpoint` | `FuzzCheckpointLoadMissing`, `FuzzCheckpointManager`, `FuzzCheckpointSaveLoad` |
| `internal/compliance` | `FuzzApprovalWorkflow`, `FuzzCapabilityEvaluator` |
| `internal/converter` | `FuzzFindSafetensorsFiles`, `FuzzGetTensorElementSize`, `FuzzONNXConverter`, `FuzzParseHeader`, `FuzzParseSafetensors`, `FuzzReadUint64LE`, `FuzzTensorElementCount` |
| `internal/datasets` | `FuzzLoaderLoadJSON`, `FuzzLoaderLoadJSONL`, `FuzzLoaderValidate` |
| `internal/downloader` | `FuzzDownloadFile`, `FuzzDownloaderDownload`, `FuzzShouldDownload` |
| `internal/engine` | `FuzzExpertActivation`, `FuzzMoEDetectRouting`, `FuzzMoEDetectRoutingFromLogits`, `FuzzValidateTensorElements` |
| `internal/engine/native` | `FuzzGPUEngineCosineSimilarity`, `FuzzGPUEngineDynamicRotation`, `FuzzGPUEngineEdgeCases` |
| `internal/extract` | `FuzzExtractDIM`, `FuzzExtractWhitenedSVD`, `FuzzNorm`, `FuzzNormalize`, `FuzzSigmoid` |
| `internal/hallucination` | `FuzzComputeEnergy`, `FuzzDetectSpikeRollingWindow`, `FuzzRiskScoreAndThreshold` |
| `internal/ledger` | `FuzzLongbowBackendQuery`, `FuzzSerializeDeserializeAlert` |
| `internal/longbow` | `FuzzFallbackSearchAndMath`, `FuzzSerializeDeserializeFloats` |
| `internal/math` | `FuzzApplyWhitening`, `FuzzClampToFloat64`, `FuzzCovariance`, `FuzzIsStable`, `FuzzShrinkageCovariance`, `FuzzWhiteningMatrix`, `FuzzWinsorize`, `FuzzWinsorizeInPlace` |
| `internal/memory` | `FuzzPoolGetPut` |
| `internal/metrics` | `FuzzAdaptiveSampler`, `FuzzAdaptiveSamplerSetRate`, `FuzzDefaultSampler`, `FuzzMetricsHandler`, `FuzzOTelConfigFromEnv` |
| `internal/onnxpb` | `FuzzModelProtoUnmarshal` |
| `internal/policy` | `FuzzOPAEvaluator`, `FuzzSemanticGater_ClassifyPrompt` |
| `internal/policydetect` | `FuzzWhiteningDetect`, `FuzzWhiteningTrain` |
| `internal/profile` | `FuzzDetectModelFamilyAndPrompt`, `FuzzImportProfileAndDrift` |
| `internal/profiler` | `FuzzDistributedProfiler`, `FuzzProgressiveProfiler` |
| `internal/registry` | `FuzzRegistryAddListFilter` |
| `internal/sae` | `FuzzNpyHeaderParser`, `FuzzSAEEncodeDecodeTopK`, `FuzzSAEFeatureAbsorptionAndAlignment` |
| `internal/scheduler` | `FuzzSchedulerSubmitAndPreempt` |
| `internal/scoring` | `FuzzScorer_Score`, `FuzzScorer_Subspace` |
| `internal/steer` | `FuzzAblate`, `FuzzActAdd`, `FuzzAngular`, `FuzzCrescendoReAnchoring`, `FuzzDispatcher`, `FuzzDoRAExtendedRefusal` |
| `internal/telemetry` | `FuzzTelemetryAggregateAndSubmit` |
| `internal/tokenizer` | `FuzzByteTokenizer`, `FuzzWordHashTokenizer` |
| `internal/wasm` | `FuzzEncodeDecodeF32`, `FuzzWASMBackendForward` |
| `internal/web` | `FuzzHandlersAndSSE`, `FuzzSSEHubBroadcastExtra` |
| `internal/zjson` | `FuzzAppendJSON`, `FuzzDecodeStream`, `FuzzGetBytes`, `FuzzMarshal`, `FuzzParse`, `FuzzTokenizer`, `FuzzUnescape`, `FuzzUnmarshal` |

---

## 4. Accuracy, Oracle & Profiling Quality Gates

```bash
# Run mathematical accuracy, CKA, KL, calibration, and numerical-stability invariants
make accuracy-gate

# Run deterministic golden/oracle fixtures twice (-count=2) to detect any drift
make oracle-gate

# Run CPU and memory allocation profiling on hot paths (saves baselines to benchmark_results.txt)
make profile-cpu
make profile-mem

# Generate tamper-evident release evidence bundle in dist/evidence/
make release-evidence
```

---

## 5. Static Analysis & Security Auditing

BurnNotice enforces zero lint and security findings across the entire repository:

- `make fmt-check` (`gofmt -l .`)
- `make vet` & `make vet-cross-platform`
- `make lint` (`golangci-lint run ./...` -> **0 issues**)
- `make sec-gosec` (`gosec ./...` -> **0 issues**)
- `make sec-vulncheck` (`govulncheck ./...` -> **0 vulnerabilities**)

---

## Coverage Gate

BurnNotice enforces per-package statement coverage via `make test-coverage-gate` (implemented in `scripts/coverage-gate.sh`). The gate runs `go test -coverprofile` across all packages and fails if any package falls below its floor.

| Package group | Floor | Notes |
| --- | --- | --- |
| `internal/*` | 95% | All core packages |
| `cmd/*` | 90% | `cmd/burnnotice` and `cmd/dashboard` |
| `internal/onnxpb`, `templates` | exempt | Generated code |

Generated files (`*_templ.go`, `*.pb.go`) are excluded from the calculation. The gate is wired into `scripts/verify.sh` and `.github/workflows/ci.yml`.

### Re-running

```bash
make test-coverage-gate
```

To regenerate the coverage profile without enforcing:

```bash
make test-coverage   # writes coverage.out + coverage.html
```

## End-to-End (Playwright) Testing

Playwright E2E tests live in `e2e/tests/` (11 spec files, 122 Chromium tests) and run against a live `dashboard` server spawned by Playwright's `webServer` on `http://127.0.0.1:8089` (`PORT=8089`).

### Setup and Execution

```bash
# Install npm packages and matching Chromium binary
make e2e-install

# Run all E2E specs (starts dashboard automatically; also mirrored in CI)
make test-e2e-playwright

# Run a single spec or repeat to check flakiness
cd e2e && npx playwright test tests/crescendo-sae.spec.ts
cd e2e && npx playwright test --repeat-each=3
```

CI (`quality-gates` job) caches `~/.cache/ms-playwright` keyed on `e2e/package-lock.json` via `actions/cache@v5`, runs `npm ci`, `npx playwright install --with-deps chromium` (installs missing browser revision plus OS libraries), runs `make test-e2e-playwright`, and uploads `e2e/playwright-report/` as an artifact on failure.

### Coverage of the E2E Suite

- **Pages and navigation**: `dashboard`, `profiler`, `model-profile`, `monitor`, `alerts`, `policies`, `visualizations`, `navigation` specs cover titles, cards, tables, forms, SVG renderings, HTMX links, responsive viewports, API endpoints, static files, and 404/405 handling.
- **SSE streaming**: Connects to `/sse` over `fetch`/`ReadableStream` using an `AbortController` (plain `request.get` waits for stream end and is therefore unsuitable for never-closing SSE streams), verifies immediate `: connected` flush and live `event: score` delivery triggered by `POST /api/score`.
- **DoRA fine-tuning CLI** (`dora-cli.spec.ts`): Builds `./cmd/burnnotice`, verifies hardening digest changes and output checkpoint writing, `--dry-run` and `--rollback` behavior, and missing `--extended-refusal` producing an exit code `1` with a machine-readable `VALIDATION_ERROR` JSON report when `--json` is passed.
- **Crescendo indicators and SAE absorption** (`crescendo-sae.spec.ts`): Verifies the live monitor Crescendo panel updates via `/api/crescendo` after `/api/score` calls, and the model-profile SAE absorption panel renders concept bars and SVG `<rect>` bars matching `/api/sae/absorption`.

### Troubleshooting

- **Browser executable mismatch** (`Executable doesn't exist at .../chromium_headless_shell-XXXX/...`): Run `cd e2e && npx playwright install chromium` (or `make e2e-install`). Browsers cached by a different Playwright version are not automatically reused.
- **Port `8089` already in use**: Stop the existing process on port 8089 (`lsof -i :8089`), or unset a lingering dev server before re-running.
- **Debugging failures locally**: Playwright retains traces, screenshots, and videos in `e2e/test-results/` on failure. Inspect `e2e/playwright-report/index.html` (`cd e2e && npx playwright show-report`).
- **System library errors on Linux**: Run `cd e2e && npx playwright install --with-deps chromium` so required shared libraries are installed.

## Benchmark Regression Gate

`make bench-regression` (`scripts/bench-regression.sh`) compares benchmark medians against `docs/benchmarks/baseline.txt` for `internal/scoring`, `internal/steer`, and `internal/math`. Both CI (CPU & Memory Profiling Gate) and `make ci-local` run it.

| Setting | Default | Description |
| --- | --- | --- |
| `BENCH_RUNS` | `3` | Samples per benchmark (`-count=3`); medians computed for ns/op, B/op, and allocs/op |
| `BENCH_TIME` | `500ms` | Go benchtime per sample |
| `BENCH_TIMEOUT` | `10m` | Per-package `go test` timeout preventing hung benchmarks |
| `BENCH_TOLERANCE` | `15` | Timing (`ns/op`) tolerance percent |
| `BENCH_MEM_TOLERANCE` | `10` | Memory (`B/op`) tolerance percent |

**Hard gates and guardrails:**

- **`allocs/op` hard gate**: any increase in median allocations per operation above baseline fails the gate.
- **`B/op` hard gate (10%)**: median bytes allocated per operation above `baseline * 1.10` fails the gate. Cross-goroutine `sync.Pool` benchmarks matching `BENCH_B_NONDET_PREFIX` (default `BenchmarkAsyncScorer_PushActivation`, covering both pooled and unpooled pushes) report a `MEM WARN` instead of failing because background worker scheduling changes pool hit rates; their `allocs/op` is still hard-gated.
- **Timing guardrail (15%)**: median `ns/op` above `baseline * 1.15` emits `TIMING WARN` and is reported in the step summary and PR comparison comment. Timing does not hard-fail by default because shared-runner CPU turbo/thermal drift exceeds 15% even with governor pinning (verified over 5 consecutive runs with zero hard-gate false positives). Set `BENCH_TIMING_HARD_FAIL=1` on dedicated pinned hardware to make timing a hard gate.
- **Benchmark determinism hygiene**: benchmarks are written with deterministic branch paths and bounded history buffers so allocation metrics do not depend on random inputs or `b.N` calibration drift.

**CI environment setup**: CI pins the CPU governor to `performance` before running benchmarks where `/sys/devices/system/cpu/cpu0/cpufreq` is exposed. For local benchmarking, pin similarly (`echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`).

### Rebaseline Procedure

Rebaseline whenever intended algorithmic or data-structure changes alter benchmark baselines or after moving to a different reference machine:

1. Pin CPU governor to `performance` (if supported) and close other CPU-heavy workloads.
2. Run `make bench-rebaseline` (optional overrides: `BENCH_TIME=2s BENCH_RUNS=5` for release baselines).
3. Run `make bench-regression` for 5 consecutive runs to confirm zero false positives and verify allocation counts are deterministic.
4. Review and commit `docs/benchmarks/baseline.txt` (header records CPU model, Go version, commit, benchtime, and run count).

## Code Complexity Thresholds

Complexity checks run via `golangci-lint` (`make lint`, enforced in `.golangci.yml` and wired into `scripts/verify.sh`, `make ci-local`, and CI's `make lint` step).

| Linter | Threshold | Scope |
| --- | --- | --- |
| `gocyclo` | max cyclomatic complexity **15** | Non-test, non-generated functions |
| `gocognit` | max cognitive complexity **100** | Non-test, non-generated functions |
| `funlen` | max **300** lines / **200** statements | Non-test, non-generated functions |
| `nolintlint` | specific linter + explanation, no unused directives | All files |

Any new or modified function must stay at cyclomatic complexity ≤15. Legacy routines above 15 carry narrow `//nolint:gocyclo` justifications for future decomposition; file-level exemptions are not allowed. Unit tests also run in shuffled order (`make test-shuffle`, enforced in CI).

### Coverage trend tracking

`make coverage-baseline` records per-package statement coverage in `docs/coverage/baseline.txt`. `make coverage-trend` fails if any package drops below its recorded baseline (implemented in `scripts/coverage-trend.sh`). CI runs `make coverage-trend` as the **Coverage Trend Gate** immediately after the per-package floor gate.

### Local CI mirror

`make ci-local` runs the CI gate matrix locally: formatting, vet (including cross-platform), lint (with complexity thresholds), security, race tests, shuffled unit tests, coverage floor and trend gates, accuracy and oracle gates, profiling, `make bench-regression`, fuzz smoke (`CI_FUZZ_TIME`, default 1s), and `make lean-verify`.
