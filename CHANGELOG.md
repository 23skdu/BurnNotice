# Changelog

All notable changes to BurnNotice are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to semantic versioning.

## [0.9.3] - 2026-12-26

### Added

- **Lean 4 formal verification**: Completed substantive proofs for CKA (`lean/BurnNotice/CKA.lean`), covariance (`Covariance.lean`), and biprojection (`Biprojection.lean`) with zero `sorry` placeholders, and added `lean-verification` CI checks and `make lean-build` / `make lean-verify` targets.
- **Fuzzing**: Expanded native Go fuzzing to 97 fuzz targets across 33 packages (all 33 non-template packages under `internal/` and `cmd/`), covering scoring, steering, analysis, engine, hallucination, checkpoint, compliance, datasets, downloader, policy detection, ONNX graph execution, WASM, and SSE broadcasting.
- **Property-based tests**: Added property invariants for cosine similarity bounds, DoRA KL divergence ceiling calibration, SAE metric ranges, and angular drift / norm preservation.
- **Local CI mirror and quality targets**: Added `make ci-local`, `bench-regression`, `coverage-baseline`, `coverage-trend`, and Lean verification targets to the root `Makefile` so local runs mirror `.github/workflows/ci.yml`.
- **Coverage trend gate**: Added `scripts/coverage-trend.sh` with `docs/coverage/baseline.txt` and wired `make coverage-trend` into CI to fail on per-package coverage regressions.
- **Cross-platform GPU support**: Added CI jobs for macOS Metal builds and `xcrun metal` shader / `clang++` Objective-C++ compilation checks, `nvcc` CUDA kernel compilation in an NVIDIA devel container, cross-platform `go vet` and test-binary compilation across 5 OS/arch targets (`linux/amd64`, `linux/arm64`, `darwin/amd64`, `darwin/arm64`, `windows/amd64`), native Linux/macOS/Windows test and WASM execution runs with per-platform baseline artifacts, and Docker build verification. Fixed `Dockerfile.cuda` to actually compile CUDA kernels and fixed `Dockerfile.metal` to cross-compile and verify real Mach-O binaries. Fixed parallel-activation float32 residual amplification in `gpu_dynamic_rotation` and added CPU-fallback/CGO parity tests plus `make gpu-check`.
- **Playwright E2E verification**: Verified all existing dashboard E2E specs pass (114/115, 1 skipped SSE test), enabled the SSE connection test with real `event: score` delivery (server now flushes initial headers/`: connected` immediately), and added E2E coverage for DoRA fine-tuning CLI output, live Crescendo dashboard indicators, and SAE feature absorption visualization — 122 tests passing with zero flakes across 3 repeats. Wired Playwright E2E (with browser caching) into CI and added `make e2e-install`.
- **Error resilience & structured errors**: Added `internal/resilience` with structured error codes and suggestions, exponential-backoff retry, and a thread-safe circuit breaker; wired retries/timeouts/circuit breakers into the HuggingFace downloader, OPA HTTP sidecar (with local-rule and FailOpen degradation), and Longbow Flight client (with local in-memory fallback); added retries for ONNX Runtime environment initialization; and added global CLI `--verbose` (`-v`), `--json` (error reports plus `validate` and `aggregate` JSON output), and `download --timeout` / `--retries` flags.
- **Granular observability (66 metrics + OTLP traces)**: Added per-layer scoring and steering latency histograms, GCAD decay, Crescendo step, DoRA hardening pass, and KV-cache re-anchor durations, profile queue depth and wait time, scheduler available memory, and GPU memory used metrics; wired previously unused SAE and steering metrics; added OTLP/HTTP trace export with steering spans (`steer.dispatch_layer`, `steer.apply_command`, `steer.crescendo.step_turn`, `steer.dora.harden_checkpoint`); and added 6 new Grafana dashboard panels.

### Changed

- **Unit and race test coverage**: Raised every `internal/*` package to at least 95% statement coverage and `cmd/*` to at least 90%, with `internal/web` at 96.1% (excluding generated `*_templ.go`).
- **Coverage floors**: Raised enforced per-package floors in `scripts/coverage-gate.sh` from 90%/85% to **95% for `internal/*` and 90% for `cmd/*`**, and fixed generated-file (`*_templ.go`, `*.pb.go`) filtering in both coverage scripts.
- **Complexity gates**: Added `.golangci.yml` enabling `gocyclo` (max cyclomatic complexity 15), `gocognit`, `funlen`, and `nolintlint`; refactored four high-complexity functions into small helpers and added narrow, explained exemptions on legacy routines.
- **Shuffled tests in CI**: Added `make test-shuffle` (`go test -shuffle=on`) to CI and `make ci-local` after eliminating shared `rootCmd` flag-state leakage in `cmd/burnnotice` tests.
- **Dependency updates**: Upgraded `golang.org/x/net` to v0.65.0 (fixing `GO-2026-7051`), `golang.org/x/sys` to v0.51.0, `golang.org/x/text` to v0.45.0, `gonum.org/v1/gonum` to v0.18.0, and OpenTelemetry SDK/exporters to v1.48.0.

### Fixed

- **CLI `eval` ragged input panic**: Added positive and negative activation row-dimension validation in `burnnotice eval` so ragged input returns a descriptive error instead of panicking during covariance estimation.
- **Documentation accuracy**: Updated fuzz target and Prometheus metric counts, verified referenced paths, CLI flags, metrics, and threat-model documentation, reconciled `docs/cli.md` with all 16 subcommands and flags, and cleaned all markdownlint violations.

## [0.9.0]

### Added

- **Crescendo re-anchoring, DoRA refusal hardening, and cross-architecture SAE alignment**: Added GCAD KV-cache decay with periodic subspace re-anchoring, Weight-Decomposed Low-Rank Adaptation (DoRA) extended-refusal weight hardening with rollback and KL ceilings, and Gemma/Llama/Qwen SAE alignment and absorption diagnostics.
- **OPA Latent-Aware Authorization**: Integrated Open Policy Agent evaluation via compiled WASM modules (wazero), REST sidecars, and compound local rules for MCP tool and multi-agent governance.

### Changed

- Upgraded the Go toolchain to 1.27 and standardized licensing and dependency automation.

[0.9.3]: https://github.com/23skdu/BurnNotice/releases/tag/v0.9.3
