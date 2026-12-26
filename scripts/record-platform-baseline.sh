#!/usr/bin/env bash
# Record a platform-specific performance baseline using native host benchmarks.
# Baseline files are written to docs/benchmarks/platforms/<GOOS>-<GOARCH>.txt.
# Usage: scripts/record-platform-baseline.sh [output_dir]
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT"

OUT_DIR="${1:-docs/benchmarks/platforms}"
GOOS_VAL="$(go env GOOS)"
GOARCH_VAL="$(go env GOARCH)"
TARGET="${GOOS_VAL}-${GOARCH_VAL}"
OUT_FILE="$OUT_DIR/${TARGET}.txt"

BENCH_TIME="${BENCH_TIME:-500ms}"
BENCH_RUNS="${BENCH_RUNS:-3}"

BENCH_TIME="$BENCH_TIME" BENCH_RUNS="$BENCH_RUNS" bash scripts/bench-regression.sh --rebaseline "$OUT_FILE" "${BENCH_TOLERANCE:-15}" "${BENCH_MEM_TOLERANCE:-10}"
echo "Platform baseline recorded: $OUT_FILE (${GOOS_VAL}/${GOARCH_VAL})"
