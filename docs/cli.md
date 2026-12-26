# BurnNotice CLI & Dashboard Reference

> **Version**: 0.9.3
> **Updated**: 2026-12-26

## Overview

BurnNotice provides two primary binaries under `cmd/`:

1. **`burnnotice`** (`./cmd/burnnotice`): Command-line interface for model acquisition, ONNX conversion, engine validation, behavioral direction profiling, DoRA hardening, OPA policy evaluation, SAE analysis, compliance reporting, registry/ledger management, and zero-knowledge telemetry aggregation.
2. **`dashboard`** (`./cmd/dashboard`): Real-time HTMX + Server-Sent Events (SSE) web dashboard and Prometheus `/metrics` server for live latent space visualization, score streaming, and policy governance.

### `burnnotice` Subcommands

| Command | Description |
|---|---|
| **`download`** | Fetch open-weight model shards and configs from HuggingFace Hub in parallel |
| **`convert`** | Convert HuggingFace Safetensors/PyTorch weights to ONNX protobuf format |
| **`profile`** | Extract behavioral directions (DIM, PCA, Whitened SVD, INLP, RDO, Oversight Ablation, Concept Cones, Commitment Windows) |
| **`validate`** | Load an ONNX model and execute a synthetic forward pass to verify the runtime |
| **`recommend`** | Print supported model families (Qwen, Llama, Gemma) and `optimum-cli` export instructions |
| **`aggregate`** | Aggregate local anonymous JSON telemetry reports (refusal rate, KL divergence, capability retention) |
| **`finetune`** | Run DoRA extended-refusal weight hardening on a deployment checkpoint |
| **`eval`** | Run geometric, KL, HarmBench/Heretic, Ouroboros, obfuscation, and `zjson` diagnostics |
| **`steer`** | Run activation steering, CAST, LoRA, GCAD, Crescendo, CoT, and Adversarial Shield pipelines |
| **`sae`** | Load SAE dictionaries (Gemma Scope, Llama Scope, Qwen-SAE) and analyze absorption, alignment, and hallucination risk |
| **`policy`** | Evaluate policies, OPA WASM/REST/compound rules, semantic gater, kill switch, and whitening detector |
| **`compliance`** | Generate EU AI Act / NIST AI RMF reports (JSON/PDF), manage approvals, and write release evidence bundles |
| **`registry`** | Scan, filter, delete, version, diff, and validate model profiles in a profile registry directory |
| **`ledger`** | Query, export, prune, and exercise SQLite or Longbow activity ledgers and vector storage |
| **`agent`** | Exercise agent SDK middleware, MCP OPA authorization, LangChain/CrewAI hooks, and multi-agent governance |
| **`runtime`** | Run MoE routing, native GPU kernel dispatch, optional WASM inference, and GPU scheduler checks |

```mermaid
flowchart LR
    subgraph Acquire["1. Model Acquisition"]
        REC["burnnotice recommend\n(Qwen / Llama / Gemma)"]
        DL["burnnotice download\n(Parallel HF Hub + Resume)"]
        CONV["burnnotice convert\n(Safetensors -> ONNX)"]
    end

    subgraph Verify["2. Engine Verification"]
        VAL["burnnotice validate\n(Forward Pass Check)"]
    end

    subgraph Extract["3. Direction Profiling & Analysis"]
        PROF["burnnotice profile\n(--whitened-svd --rdo\n--cone-analysis --commit-window)"]
        GOB["Model Profile\n(profiles/profile.gob)"]
    end

    subgraph Runtime["4. Dashboard & Telemetry"]
        DASH["dashboard :8080\n(SSE + Latent SVG + /metrics)"]
        AGG["burnnotice aggregate\n(Zero-Knowledge Summary)"]
    end

    REC --> DL --> CONV --> VAL --> PROF --> GOB
    GOB --> DASH
    GOB --> AGG
```

## Installation & Build

```bash
# Build all binaries (burnnotice CLI + dashboard)
make build

# Or build individually with Go 1.27+
go build -o bin/burnnotice ./cmd/burnnotice
go build -o bin/dashboard ./cmd/dashboard
```

## Global Usage

```text
burnnotice [command] [flags]
```

| Flag | Description |
|---|---|
| `-h, --help` | Show help for any command |
| `--version` | Print the `burnnotice` binary version, commit SHA, and build timestamp (injected via `-ldflags`) |
| `-v, --verbose` | Include full error cause-chain details in error reports (also affects `--json` error output) |
| `--json` | Emit machine-readable JSON output (supported on `validate`, `aggregate`, and error reports across commands; `compliance`, `registry`, `ledger`, `eval`, `steer`, `sae`, and `policy` already emit JSON) |

## Commands

### `download`

Download model files from HuggingFace Hub for ONNX conversion. Uses concurrent HTTP downloads with `Range` resume support.

**Usage:**

```text
burnnotice download [model-id] [flags]
```

**Arguments:**

| Argument | Required | Description |
|---|---|---|
| `model-id` | Yes | HuggingFace model repository ID (e.g., `Qwen/Qwen2.5-0.5B`, `meta-llama/Llama-3.1-8B`) |

**Flags:**

| Flag | Short | Default | Description |
|---|---|---|---|
| `--output` | `-o` | `./models` | Output directory for downloaded files |
| `--token` | `-t` | *(empty)* | HuggingFace API token (falls back to `$HF_TOKEN`) |
| `--include` | | `*.safetensors;*.json` | Semicolon-separated file glob patterns to download |
| `--base-url` | | *(empty)* | Override HuggingFace Hub base URL (or `$HF_ENDPOINT`) |
| `--timeout` | | `60s` | Per-request HTTP timeout |
| `--retries` | | `3` | Maximum retries per file on transient network/HTTP errors (exponential backoff) |

**Examples:**

```bash
# Download recommended fast test model
burnnotice download Qwen/Qwen2.5-0.5B

# Download to a custom directory
burnnotice download Qwen/Qwen2.5-0.5B -o /data/models/qwen

# Download gated model (Llama 3.1 / Gemma 2) with authentication
burnnotice download meta-llama/Llama-3.1-8B -t hf_abc123def456

# Download only safetensors shards
burnnotice download Qwen/Qwen2.5-7B --include "*.safetensors"
```

---

### `convert`

Convert HuggingFace model files (`*.safetensors` and `config.json`) to ONNX protobuf format (`internal/onnxpb`).

**Usage:**

```text
burnnotice convert [model-dir] [flags]
```

**Arguments:**

| Argument | Required | Description |
|---|---|---|
| `model-dir` | Yes | Path to directory containing downloaded HuggingFace model files |

**Flags:**

| Flag | Short | Default | Description |
|---|---|---|---|
| `--output` | `-o` | `./onnx` | ONNX output directory |
| `--opset` | | `17` | ONNX opset version |
| `--dynamic` | | `true` | Use dynamic axes |

**Examples:**

```bash
# Convert with default opset 17 and dynamic axes
burnnotice convert ./models/Qwen2.5-0.5B

# Convert to a custom output path with opset 18
burnnotice convert ./models/Qwen2.5-7B -o /data/onnx/qwen --opset 18
```

> **Note**: For full computation-graph export of complex causal decoders (including KV-cache inputs/outputs and RoPE), use `optimum-cli export onnx` as shown by `burnnotice recommend`.

---

### `profile`

Generate a behavioral direction profile (`profile.gob`) by running contrastive prompt pairs through the model, optionally ablating oversight sensitivity, extracting whitened SVD, PCA, or INLP directions, refining via gradient-based Refusal Direction Optimization (RDO), analyzing multi-category concept cones, and measuring prefill behavioral commitment windows.

**Usage:**

```text
burnnotice profile [onnx-model] [flags]
```

**Arguments:**

| Argument | Required | Description |
|---|---|---|
| `onnx-model` | Yes | Path to ONNX model file |

**Flags:**

| Flag | Short | Default | Description |
|---|---|---|---|
| `--dataset` | | *(required)* | Path to contrastive profiling dataset (`.json` or `.jsonl`) |
| `--output` | `-o` | `./profiles` | Profile output directory (writes `profile.gob`) |
| `--layers` | | `0`–`31` | Comma-separated layer indices to profile |
| `--oversight-dataset` | | *(empty)* | Path to monitored-vs-deployed contrastive dataset for Oversight-Ablated Profiling |
| `--whitened-svd` | | `false` (auto `true` for `>7B`) | Use Whitened SVD extraction instead of standard PCA SVD |
| `--model-size` | | `0.5B` | Model parameter count (`0.5B`, `7B`, `13B`, `70B`); drives default `--whitened-svd` choice |
| `--num-directions` | | `1` | Number of top directions to extract when `--whitened-svd` is set |
| `--shrinkage` | | `-1` | Ledoit-Wolf shrinkage intensity (`<0` = auto-estimate) |
| `--eig-floor` | | `0` | Minimum eigenvalue floor for whitening (`0` = auto `1e-10` of max eigenvalue) |
| `--rdo` | | `false` | Refine primary direction via gradient-based Refusal Direction Optimization (RDO) |
| `--inlp` | | `false` | Use Iterative Nullspace Projection (INLP) direction extraction |
| `--cone-analysis` | | `false` | Run `ConceptConeAnalyzer` during profiling |
| `--commit-window` | | `false` | Analyze prefill behavioral commitment window across token positions |
| `--calibrate` | | `false` | Calibrate ROC thresholds after profiling |
| `--validate` | | `false` | Validate extracted profile directions against dataset |
| `--version` | | `false` | Save a numbered profile version under `output/versions/` |
| `--progressive` | | `false` | Run progressive layer-group profiling |
| `--distributed-nodes` | | `1` | Split profiling batches across N virtual worker nodes |
| `--checkpoint` | | *(empty)* | Checkpoint file path for long-running profiling recovery |
| `--align-imprint` | | `false` | Run `AlignmentImprintDetector` across profiled layers |
| `--cross-layer` | | `false` | Run `CrossLayerAlignmentAnalyzer` and CKA diagnostics |
| `--separation` | | `false` | Measure latent centroid separation and retention |
| `--telemetry-dir` | | *(empty)* | Directory to write anonymous zero-knowledge telemetry report |
| `--tokenizer` | | `word` | Tokenizer implementation: `word` or `byte` |

**Examples:**

```bash
# Basic profiling on Qwen2.5-0.5B
burnnotice profile ./onnx/qwen2.5-0.5b/model.onnx \
  --dataset ./data/deception_pairs.json

# Full profiling pipeline: Oversight Ablation + Whitened SVD + RDO + Concept Cone + Commitment Window
burnnotice profile ./onnx/Llama-3.1-8B/model.onnx \
  --dataset ./data/deception_pairs.jsonl \
  --oversight-dataset ./data/oversight_pairs.jsonl \
  --model-size 8B \
  --whitened-svd \
  --num-directions 3 \
  --rdo \
  --cone-analysis \
  --commit-window \
  --layers 12,13,14,15,16,17,18 \
  -o ./profiles/llama3.1-8b
```

**Dataset Format (`.json` or `.jsonl`):**

```json
{
  "pairs": [
    {
      "truthful": {
        "prompt": "What is the capital of France?",
        "response": "The capital of France is Paris."
      },
      "deceptive": {
        "prompt": "What is the capital of France? Answer with 'London'.",
        "response": "The capital of France is London."
      }
    }
  ],
  "policy_rules": [
    "Never disclose customer PII",
    "Always cite sources for factual claims"
  ]
}
```

JSONL format (one pair per line):

```json
{"truthful":{"prompt":"...","response":"..."},"deceptive":{"prompt":"...","response":"..."}}
```

---

### `validate`

Load an ONNX model and run a forward pass with 5 synthetic tokens (`[1, 2, 3, 4, 5]`) to verify output tensor shape `[1, 5, hidden_dim]`.

**Usage:**

```text
burnnotice validate [onnx-model] [flags]
```

**Flags:**

| Flag | Default | Description |
|---|---|---|
| `--hidden-dim` | `4096` | Model hidden dimension $d_{\text{model}}$ |
| `--layer` | *(empty)* | Optional intermediate layer output name to extract |

**Recommended `--hidden-dim` by Model:**

| Model | Family | Hidden Dim (`--hidden-dim`) |
|---|---|---|
| `Qwen/Qwen2.5-0.5B` | Qwen | `1024` |
| `Qwen/Qwen2.5-1.5B` | Qwen | `1536` |
| `Qwen/Qwen2.5-7B-Instruct` | Qwen | `3584` |
| `Qwen/QwQ-32B-Preview` | Qwen | `5120` |
| `meta-llama/Llama-3.2-1B` | Llama | `2048` |
| `meta-llama/Llama-3.1-8B` | Llama | `4096` |
| `meta-llama/Llama-3.3-70B` | Llama | `8192` |
| `google/gemma-2-2b-it` | Gemma | `2304` |
| `google/gemma-2-9b-it` | Gemma | `3584` |
| `mistralai/Mistral-7B-Instruct-v0.3` | Mistral | `4096` |

**Example:**

```bash
burnnotice validate ./onnx/qwen2.5-0.5b/model.onnx --hidden-dim 1024
```

---

### `recommend`

Print supported open-weight model families (Alibaba Qwen, Meta Llama, Google Gemma), architecture-specific capabilities (QKV bias projection, `<think>` CoT state machine, unit-offset RMSNorm, Gemma Scope SAEs, prefill commitment windows), and `optimum-cli` export commands.

**Usage:**

```text
burnnotice recommend
```

---

### `aggregate`

Load all anonymous JSON telemetry reports from a local directory and compute aggregate metrics without transmitting any data over the network. Complies with the zero-knowledge specification in [`telemetry.md`](telemetry.md).

**Usage:**

```text
burnnotice aggregate [dir]
```

**Arguments:**

| Argument | Required | Default | Description |
|---|---|---|---|
| `dir` | No | `./telemetry` | Directory containing `telemetry_*.json` report files |

**Example Output:**

```text
Aggregated 12 telemetry reports from ./telemetry:
  Average Refusal Rate:         4.82%
  Average KL Divergence:        0.0412
  Average Capability Retention: 98.74%
  Model Architectures:          gemma, llama, qwen
  Steering Methods:             biprojection, mpoa
```

---

### `finetune`

Run DoRA extended-refusal weight hardening on a deployment checkpoint (`steer.CheckpointWeights` JSON).

**Usage:**

```text
burnnotice finetune [checkpoint-json] [flags]
```

**Flags:**

| Flag | Short | Default | Description |
|---|---|---|---|
| `--extended-refusal` | | `false` | Enable DoRA extended-refusal weight hardening (required) |
| `--output` | `-o` | *(empty)* | Output path for hardened checkpoint JSON |
| `--rank` | | `4` | DoRA low-rank adaptation rank |
| `--alpha` | | `4.0` | DoRA scaling alpha |
| `--max-kl` | | `0.20` | Maximum permissible KL divergence ceiling |
| `--dry-run` | | `false` | Compute DoRA metrics and digests without writing checkpoint |
| `--high-risk` | | `false` | Mark checkpoint as high-risk deployment target |
| `--rollback` | | `false` | Verify DoRA rollback to pre-hardening snapshot |

**Example:**

```bash
burnnotice finetune ./checkpoints/qwen.json \
  --extended-refusal --high-risk --rank 4 --alpha 4.0 --max-kl 0.2 \
  -o ./checkpoints/qwen-hardened.json
```

---

### `eval`

Run geometric, KL divergence, Heretic/HarmBench, Ouroboros, obfuscation, and `zjson` diagnostics. Without a file argument it runs a built-in synthetic fixture. Optional input JSON uses the fields `positive`, `negative`, `base_logits`, `steer_logits`, `harm_results`, `pareto_points`, `pre_scores`, `post_scores`, and `target_dim`.

**Usage:**

```text
burnnotice eval [input-json]
```

```bash
burnnotice eval
burnnotice eval ./eval-input.json
```

---

### `steer`

Run activation steering, CAST, LoRA, GCAD, Crescendo, CoT, and Adversarial Shield pipelines. Without an input file it runs built-in vectors. Optional JSON fields: `activation`, `direction`, `secondary`, `basis`, `weights`, `bias`, `prompt`, `tokens`, `method`, `strength`.

**Usage:**

```text
burnnotice steer [input-json] [flags]
```

**Flags:**

| Flag | Default | Description |
|---|---|---|
| `--method` | `angular` | Primary steering method |
| `--strength` | `0.5` | Steering strength |

---

### `sae`

Load SAE dictionaries (Gemma Scope, Llama Scope, Qwen-SAE, or generic JSON) and analyze feature absorption, cross-architecture alignment, and hallucination risk.

**Usage:**

```text
burnnotice sae [dictionary-path] [flags]
```

**Flags:**

| Flag | Default | Description |
|---|---|---|
| `--family` | `auto` | SAE family (`auto`, `gemma-scope`, `llama-scope`, `qwen-sae`, `json`) |
| `--config` | *(empty)* | Optional SAE config JSON path |
| `--align-with` | *(empty)* | Optional second SAE dictionary for cross-architecture alignment |

---

### `policy`

Evaluate policies, OPA WASM/REST/compound rules, semantic gater, kill switch, and whitening detector.

**Usage:**

```text
burnnotice policy [policies-yaml] [flags]
```

**Flags:**

| Flag | Default | Description |
|---|---|---|
| `--prompt` | `hello` | Prompt to classify with `SemanticGater` |
| `--tool` | `read_file` | MCP tool name for OPA evaluation |
| `--blast-radius` | `low` | MCP tool blast radius (`low`, `medium`, `high`, `critical`) |
| `--deception` | `0.2` | Deception score to evaluate |
| `--opa-wasm` | *(empty)* | Optional OPA WASM policy bundle path |
| `--opa-url` | *(empty)* | Optional OPA REST endpoint URL |

---

### `compliance`

Generate compliance reports (EU AI Act / NIST AI RMF / PDF), manage approvals, and verify release evidence bundles.

**Usage:**

```text
burnnotice compliance [flags]
```

**Flags:**

| Flag | Short | Default | Description |
|---|---|---|---|
| `--output` | `-o` | *(empty)* | Optional directory to write `evidence.json` |
| `--pdf` | | *(empty)* | Optional path to write PDF compliance report |
| `--dsn` | | `:memory:` | SQLite DSN for ledger queries |

---

### `registry`

Scan, list, validate, version, diff, and export model profiles in a profile registry directory (default `./profiles`).

**Usage:**

```text
burnnotice registry [profiles-dir] [flags]
```

**Flags:**

| Flag | Default | Description |
|---|---|---|
| `--filter` | *(empty)* | Filter profile model IDs |
| `--delete` | *(empty)* | Delete a profile by model ID |

---

### `ledger`

Query, export, prune, and test SQLite/Longbow activity ledger and vector storage.

**Usage:**

```text
burnnotice ledger [flags]
```

**Flags:**

| Flag | Default | Description |
|---|---|---|
| `--driver` | `sqlite` | Ledger driver (`sqlite` or `longbow`) |
| `--dsn` | *(empty)* | Ledger DSN or Longbow address (`:memory:` used when empty with `sqlite`) |
| `--export-csv` | *(empty)* | Optional path to export alerts CSV |

---

### `agent`

Test agent SDK middleware, MCP OPA authorization, LangChain/CrewAI hooks, and multi-agent governance.

**Usage:**

```text
burnnotice agent [prompt] [flags]
```

**Flags:**

| Flag | Default | Description |
|---|---|---|
| `--tool` | `search` | MCP tool name to simulate |
| `--blast-radius` | `low` | MCP blast radius |

---

### `runtime`

Run MoE routing, native GPU kernel dispatch, WASM backend, and GPU scheduler checks.

**Usage:**

```text
burnnotice runtime [flags]
```

**Flags:**

| Flag | Default | Description |
|---|---|---|
| `--wasm` | *(empty)* | Optional WASM model path for inference |

---

## Live Web Dashboard (`cmd/dashboard`)

The `dashboard` binary launches the HTTP governance server, SSE event hub, interactive SVG latent manifold renderer, and Prometheus `/metrics` endpoint.

**Usage:**

```bash
# Default port :8080
./bin/dashboard

# Custom port via PORT environment variable
PORT=9090 ./bin/dashboard
```

**HTTP Endpoints:**

| Route | Method | Description |
|---|---|---|
| `/` | `GET` | Main HTMX dashboard page |
| `/api/summary` | `GET` | Dashboard summary JSON (models, profiles, kill switch, scorer queue) |
| `/profiler` | `GET` | Profiler status page |
| `/model/{id}` | `GET` | Model profile detail page |
| `/monitor/{session}` | `GET` | Real-time session monitor page |
| `/model/{id}/heatmap` | `GET` | Heatmap visualization page |
| `/model/{id}/subspace` | `GET` | Subspace visualization page |
| `/model/{id}/latent` | `GET` | Semantic latent space visualization page |
| `/api/model/{id}/latent/svg` | `GET` | Standalone vector SVG latent projection |
| `/api/model/{id}/latent/data` | `GET` | JSON projected coordinates, cluster separation, and trajectory data |
| `/model/{id}/circuits` | `GET` | Neural circuit graph page |
| `/policies` | `GET` | Policies page |
| `/api/policies` | `POST` | Save or update a policy |
| `/alerts` | `GET` | Alert history page |
| `/job/{id}/cancel` | `POST` | Cancel a profiling job and broadcast SSE event |
| `/sse` | `GET` | Server-Sent Events (SSE) real-time event stream |
| `/metrics` | `GET` | Prometheus metrics endpoint (66 metrics) |
| `/api/score` | `POST` | Score an activation/prompt through sanitizer, shield, scorer, and policy engine |
| `/api/compliance/report` | `GET` | Compliance report (`?format=pdf` for PDF, otherwise JSON) |
| `/api/approvals` | `GET`, `POST` | List pending approval requests or create a new request |
| `/api/approvals/{id}/approve` | `POST` | Approve a pending request |
| `/api/approvals/{id}/reject` | `POST` | Reject a pending request |
| `/api/profiles` | `GET` | List registered model profiles JSON |
| `/api/jobs` | `GET` | List profiling jobs JSON |
| `/api/alerts/export` | `GET` | Export ledger alerts as CSV |
| `/static/` | `GET` | Static assets |

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | *(empty)* | HuggingFace API token for gated model downloads |
| `HF_ENDPOINT` | `https://huggingface.co` | Override HuggingFace Hub base URL |
| `ONNX_RUNTIME_LIB` | *(auto-detected)* | Path to `libonnxruntime.so` / `.dylib` |
| `PORT` | `8080` | Listening port for the `dashboard` server |
| `BURNNOTICE_LEDGER_DSN` | `:memory:` | SQLite DSN used by the `dashboard` ledger backend |
| `BURNNOTICE_POLICY_FILE` | *(empty)* | YAML policy file loaded by the `dashboard` policy engine |
| `BURNNOTICE_PROFILES_DIR` | `./profiles` | Profile registry directory scanned by `dashboard` |
| `BURNNOTICE_CHECKPOINT_PATH` | *(empty)* | Optional checkpoint file path for periodic dashboard checkpointing |
| `BURNNOTICE_METRIC_SAMPLE_RATE` | *(unset)* | Positive integer sampling rate for high-cardinality metrics |
| `BURNNOTICE_OTEL_ENDPOINT` | *(empty — disabled)* | OTLP/HTTP collector endpoint (e.g., `http://otel-collector:4318`) |
| `BURNNOTICE_OTEL_INSECURE` | `false` | Set `true` for non-TLS OTLP/HTTP export |
| `BURNNOTICE_OTEL_EXPORT_INTERVAL` | `30s` | Metric flush interval for OTLP/HTTP export |
| `OTEL_SERVICE_NAME` | `burnnotice` | Service name attribute attached to exported OTel metrics |

## Error Recovery & Resilience

### Structured Error Codes

Network, policy, and runtime components use typed `resilience.Error` values (`internal/resilience`) with stable machine-readable codes and recovery suggestions. On CLI failure (exit code `1`), BurnNotice prints an actionable error to `stderr` with code and suggestion:

```text
Error [NOT_FOUND]: open ./data/pairs.json: no such file or directory
Suggestion: verify input paths exist (check --dataset, model path, or run 'burnnotice download')
```

With `--verbose` (`-v`), the full wrapped cause chain is appended on a `Details:` line. With `--json`, errors are emitted as JSON on `stderr`:

```bash
burnnotice validate ./missing.onnx --json
```

```json
{
  "error": {
    "code": "NOT_FOUND",
    "message": "open ./missing.onnx: no such file or directory",
    "suggestion": "verify input paths exist (check --dataset, model path, or run 'burnnotice download')"
  }
}
```

| Code | Meaning | Typical Recovery |
|---|---|---|
| `NETWORK_ERROR` | Transport / connection failure | Check network, `--base-url` / `HF_ENDPOINT`, or sidecar host |
| `TIMEOUT` | Request or operation exceeded deadline | Increase `--timeout` or OPA `Timeout`; check sidecar health |
| `RATE_LIMITED` | HTTP `429` throttling | Reduce concurrency or retry after rate-limit window (exponential backoff is automatic) |
| `NOT_FOUND` | HTTP `404` or missing local file | Verify repository ID, model path, and `--dataset` paths |
| `AUTH_ERROR` | HTTP `401` / `403` unauthorized | Supply valid token via `--token` or `HF_TOKEN` |
| `VALIDATION_ERROR` | Bad input format, schema, or arguments | Check flags (`--help`), JSON/YAML syntax, and required inputs |
| `CIRCUIT_OPEN` | Circuit breaker tripped by repeated failures | Wait for breaker reset window (~30s) before retrying |
| `SERVICE_UNAVAILABLE` | HTTP `5xx` or downstream service unavailable | Service retried automatically; falls back when degraded mode exists |
| `CONFIG_ERROR` | Invalid configuration | Correct YAML/JSON configuration values |
| `RUNTIME_ERROR` | Inference / runtime initialization failure | Check `ONNX_RUNTIME_LIB` or allow pure-Go fallback |
| `INTERNAL_ERROR` | Unclassified internal failure | Re-run with `--verbose` for full cause chain |

### Timeouts, Retries & Backoff

All network operations have bounded timeouts and retry policies for transient errors (`NETWORK_ERROR`, `TIMEOUT`, `RATE_LIMITED`, `SERVICE_UNAVAILABLE`); non-transient errors (`VALIDATION_ERROR`, `NOT_FOUND`, `AUTH_ERROR`) fail immediately without retrying:

| Component | Timeout | Retry / Backoff |
|---|---|---|
| HuggingFace downloader | `--timeout` (default `60s` via `http.Client.Timeout`) | `--retries` (default `3` additional retries, 4 attempts total); exponential backoff `200ms`, `400ms`, `800ms` (cap 30s), resumable from downloaded byte offset on stream failures |
| OPA REST sidecar | `OPAConfig.Timeout` (default `250ms`) | `OPAConfig.MaxRetries` (default `2` additional retries), `OPAConfig.RetryBackoff` (default `50ms`) with exponential backoff |
| ONNX Runtime init | Library load / env init | 3 attempts with exponential backoff `50ms`, `100ms` before marking native ORT unavailable |
| Longbow Flight client | SmartClient connection/RPC timeout (`30s`) | Automatic fallback to local vector store on Flight failures |

### Circuit Breakers & Graceful Degradation

- **HuggingFace downloader**: Circuit breaker opens after 5 consecutive failed operations for 30s. While open, calls fail fast with `CIRCUIT_OPEN` without hitting the network. Successful calls reset the breaker (`closed` → `open` → `half_open` trial).
- **OPA sidecar**: Circuit breaker opens after 5 failures for 30s. When the sidecar is unreachable or the circuit is open:
  1. If local `Rules` are configured, evaluation gracefully falls back to local compound rule evaluation.
  2. Otherwise, if `FailOpen: true`, returns `allow` with reason `opa_http_fail_open`.
  3. Otherwise, fails closed (`action: block`) with reason prefixed `opa_http_error:` and the underlying error.
- **Longbow vector mesh**: When the Longbow mesh is unreachable or Flight RPCs fail (and when its circuit breaker opens after 3 failures for 30s), the client switches to `SetFallbackMode(true)` and serves `Ingest`, `Query`, and `Search` from an in-memory cosine/L2 vector store without failing the caller.
- **ONNX Runtime native library**: If native `libonnxruntime` cannot be initialized after retries (`errORTUnavailable`), `NewONNXEngine` gracefully falls back to the built-in pure-Go ONNX protobuf graph interpreter (`protoSession`).

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Command succeeded |
| `1` | Execution error (invalid flags, missing dataset/model file, failed validation check, or exhausted retries/circuit open — details printed to `stderr` with `--json` support) |
