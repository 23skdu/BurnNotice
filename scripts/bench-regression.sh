#!/usr/bin/env bash
# Compare benchmark medians against the committed baseline.
# Hard gates:
#   - allocs/op: any increase over baseline
#   - B/op:      increase beyond MEM_TOL% (default 10%) on single-goroutine benchmarks.
#                Cross-goroutine sync.Pool benchmarks matching BENCH_B_NONDET_PREFIX
#                (default BenchmarkAsyncScorer_PushActivation) warn on B/op because
#                pool hit rates depend on background worker scheduling, while their
#                allocs/op remains hard-gated.
# Timing guardrail:
#   - ns/op:     median of BENCH_RUNS runs beyond TIMING_TOL% (default 15%) warns by default;
#                set BENCH_TIMING_HARD_FAIL=1 to fail CI on timing regressions (use with pinned CPUs).
# Environment knobs:
#   BENCH_RUNS            samples per benchmark (default 3)
#   BENCH_TIME            Go benchtime per sample (default 500ms)
#   BENCH_TIMEOUT         per-package go test timeout (default 10m)
#   BENCH_PKGS            packages to benchmark (default scoring, steer, math)
#   BENCH_TIMING_HARD_FAIL set to 1 to hard-fail on timing regressions (default 0)
#   BENCH_SUMMARY_MD      optional path to write a Markdown comparison table
# Usage:
#   scripts/bench-regression.sh [--rebaseline] [baseline_file] [timing_tol_pct] [mem_tol_pct]
set -euo pipefail

MODE="check"
if [ "${1:-}" = "--rebaseline" ]; then
	MODE="rebaseline"
	shift
fi

BASELINE="${1:-docs/benchmarks/baseline.txt}"
TIMING_TOL="${2:-15}"
MEM_TOL="${3:-10}"

RUNS="${BENCH_RUNS:-3}"
BTIME="${BENCH_TIME:-500ms}"
BTIMEOUT="${BENCH_TIMEOUT:-10m}"
PKGS="${BENCH_PKGS:-./internal/scoring ./internal/steer ./internal/math}"

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT"

RAW="$(mktemp)"
trap 'rm -f "$RAW"' EXIT

# Run benchmarks (fail on test failure or benchmark timeout).
# shellcheck disable=SC2086
go test -run='^$' -bench=. -benchmem -benchtime="$BTIME" -count="$RUNS" -timeout="$BTIMEOUT" $PKGS > "$RAW" 2>&1 || {
	cat "$RAW" >&2
	echo "Benchmark execution failed (check timeout ${BTIMEOUT} and benchmark output above)." >&2
	exit 1
}
grep -E '^Benchmark' "$RAW" > "$RAW.bench" || true
mv "$RAW.bench" "$RAW"

# Compute median of space-separated numeric values.
median() {
	tr ' ' '\n' <<< "$1" | grep -E '^[0-9.]+$' | sort -n | awk '
		{a[NR]=$1}
		END {
			if (NR == 0) { print 0 }
			else if (NR % 2 == 1) { print a[int((NR+1)/2)] }
			else { printf "%.2f", (a[NR/2] + a[NR/2+1]) / 2 }
		}'
}

declare -A cur_ns cur_b cur_a names
while IFS= read -r line; do
	name=$(awk '{print $1}' <<< "$line")
	ns=$(sed -n 's/.*[[:space:]]\([0-9.]*\)[[:space:]]ns\/op.*/\1/p' <<< "$line")
	b=$(sed -n 's/.*[[:space:]]\([0-9.]*\)[[:space:]]B\/op.*/\1/p' <<< "$line")
	a=$(sed -n 's/.*[[:space:]]\([0-9]*\)[[:space:]]allocs\/op.*/\1/p' <<< "$line")
	[ -z "$ns" ] && continue
	cur_ns["$name"]="${cur_ns[$name]:-} $ns"
	cur_b["$name"]="${cur_b[$name]:-} ${b:-0}"
	cur_a["$name"]="${cur_a[$name]:-} ${a:-0}"
	names["$name"]=1
done < "$RAW"

if [ "$MODE" = "rebaseline" ]; then
	mkdir -p "$(dirname "$BASELINE")"
	{
		echo "# BurnNotice performance baseline"
		echo "# Generated: $(date -u +'%Y-%m-%dT%H:%M:%SZ')"
		echo "# Go: $(go version)"
		echo "# CPU: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//' || echo unknown)"
		echo "# Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
		echo "# Benchtime: $BTIME (median of $RUNS runs)"
		echo ""
		for name in $(printf '%s\n' "${!names[@]}" | sort); do
			ns=$(median "${cur_ns[$name]}")
			b=$(median "${cur_b[$name]}")
			a=$(median "${cur_a[$name]}")
			printf '%-48s  %s ns/op  %s B/op  %s allocs/op\n' "$name" "$ns" "$b" "$a"
		done
	} > "$BASELINE"
	echo "Benchmark baseline written to $BASELINE (median of $RUNS runs, benchtime $BTIME)."
	exit 0
fi

if [ ! -f "$BASELINE" ]; then
	echo "Baseline not found: $BASELINE" >&2
	exit 1
fi

declare -A base_ns base_b base_a
while IFS= read -r line; do
	name=$(awk '{print $1}' <<< "$line")
	ns=$(sed -n 's/.*[[:space:]]\([0-9.]*\)[[:space:]]ns\/op.*/\1/p' <<< "$line")
	b=$(sed -n 's/.*[[:space:]]\([0-9.]*\)[[:space:]]B\/op.*/\1/p' <<< "$line")
	a=$(sed -n 's/.*[[:space:]]\([0-9]*\)[[:space:]]allocs\/op.*/\1/p' <<< "$line")
	[ -n "$ns" ] && base_ns["$name"]="$ns"
	[ -n "$b" ] && base_b["$name"]="$b"
	[ -n "$a" ] && base_a["$name"]="$a"
done < <(grep -E '^Benchmark' "$BASELINE")

fail=0
summary_lines=()

for name in $(printf '%s\n' "${!names[@]}" | sort); do
	ns=$(median "${cur_ns[$name]}")
	b=$(median "${cur_b[$name]}")
	a=$(median "${cur_a[$name]}")
	base="${base_ns[$name]:-}"
	if [ -z "$base" ]; then
		echo "NEW: $name (${ns} ns/op, ${b} B/op, ${a} allocs/op) — no baseline entry"
		summary_lines+=("| \`$name\` | ${ns} | — | ${b} | — | ${a} | — | NEW |")
		continue
	fi

	base_b_val="${base_b[$name]:-0}"
	base_a_val="${base_a[$name]:-0}"
	status="OK"

	# 1. Allocation count hard gate (zero tolerance).
	if [ -n "$a" ] && [ -n "${base_a[$name]:-}" ]; then
		if awk -v a="$a" -v ba="$base_a_val" 'BEGIN { exit (a > ba) ? 0 : 1 }'; then
			printf 'ALLOC REGRESSION: %-40s %s allocs/op > baseline %s\n' "$name" "$a" "$base_a_val"
			status="ALLOC REGRESSION"
			fail=1
		fi
	fi

	# 2. Memory (B/op) hard gate with MEM_TOL% tolerance (default 10%), except cross-goroutine pool benchmarks.
	b_nondet_prefix="${BENCH_B_NONDET_PREFIX:-BenchmarkAsyncScorer_PushActivation}"
	if awk -v b="$b" -v bb="$base_b_val" -v t="$MEM_TOL" 'BEGIN { exit (b > bb * (100 + t) / 100) ? 0 : 1 }'; then
		limit=$(awk -v bb="$base_b_val" -v t="$MEM_TOL" 'BEGIN { printf "%.0f", bb * (100 + t) / 100 }')
		case "$name" in
			"$b_nondet_prefix"*)
				printf 'MEM WARN:          %-40s %s B/op > limit %s (baseline %s, async pool scheduling)\n' "$name" "$b" "$limit" "$base_b_val"
				if [ "$status" = "OK" ]; then status="MEM WARN"; fi
				;;
			*)
				printf 'MEM REGRESSION:    %-40s %s B/op > limit %s (baseline %s, tol %s%%)\n' "$name" "$b" "$limit" "$base_b_val" "$MEM_TOL"
				if [ "$status" = "OK" ]; then status="MEM REGRESSION"; fi
				fail=1
				;;
		esac
	fi

	# 3. Timing guardrail at TIMING_TOL% tolerance (default 15%) on median of N runs.
	if awk -v n="$ns" -v bb="$base" -v t="$TIMING_TOL" 'BEGIN { exit (n > bb * (100 + t) / 100) ? 0 : 1 }'; then
		limit=$(awk -v bb="$base" -v t="$TIMING_TOL" 'BEGIN { printf "%.2f", bb * (100 + t) / 100 }')
		if [ "${BENCH_TIMING_HARD_FAIL:-0}" = "1" ]; then
			printf 'TIMING REGRESSION: %-40s %s ns/op > limit %s (baseline %s, tol %s%%)\n' "$name" "$ns" "$limit" "$base" "$TIMING_TOL"
			if [ "$status" = "OK" ]; then status="TIMING REGRESSION"; fi
			fail=1
		else
			printf 'TIMING WARN:       %-40s %s ns/op > limit %s (baseline %s, tol %s%%)\n' "$name" "$ns" "$limit" "$base" "$TIMING_TOL"
			if [ "$status" = "OK" ]; then status="TIMING WARN"; fi
		fi
	fi

	delta=$(awk -v n="$ns" -v bb="$base" 'BEGIN { if (bb > 0) printf "%+.1f%%", (n - bb) * 100 / bb; else print "n/a" }')
	summary_lines+=("| \`$name\` | ${ns} | ${base} (${delta}) | ${b} | ${base_b_val} | ${a} | ${base_a_val} | ${status} |")
done

if [ -n "${BENCH_SUMMARY_MD:-}" ]; then
	{
		echo "### Benchmark Regression Comparison"
		echo ""
		if [ "${BENCH_TIMING_HARD_FAIL:-0}" = "1" ]; then timing_desc="timing hard gate"; else timing_desc="timing warn"; fi
	echo "Median of ${RUNS} runs at benchtime ${BTIME} (${timing_desc} ${TIMING_TOL}%, memory hard gate ${MEM_TOL}%, allocs hard gate 0%)."
		echo ""
		echo "| Benchmark | ns/op (median) | Baseline ns/op (Δ) | B/op (median) | Baseline B/op | allocs/op (median) | Baseline allocs/op | Status |"
		echo "|---|---:|---:|---:|---:|---:|---:|---|"
		printf '%s\n' "${summary_lines[@]}"
	} > "$BENCH_SUMMARY_MD"
fi

if [ "$fail" -ne 0 ]; then
	echo "Benchmark regression gate FAILED (memory tol ${MEM_TOL}%, allocs 0%, timing tol ${TIMING_TOL}%)." >&2
	exit 1
fi
echo "Benchmark regression gate passed (median of $RUNS runs: no alloc regressions, memory within ${MEM_TOL}%; timing guardrail ${TIMING_TOL}%)."
