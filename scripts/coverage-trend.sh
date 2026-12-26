#!/usr/bin/env bash
# Per-package statement-coverage trend tracking for BurnNotice.
# Records coverage baselines and fails when any package regresses.
# Usage: scripts/coverage-trend.sh [--write|--check] [baseline_file]
set -euo pipefail

MODE="${1:---check}"
BASELINE="${2:-docs/coverage/baseline.txt}"
ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT"

PROFILE="$(mktemp)"
trap 'rm -f "$PROFILE"' EXIT
go test -coverprofile="$PROFILE" ./... >/dev/null 2>&1

current="$(awk '
	NR > 1 {
		file = $1
		sub(/:.*/, "", file)
		if (file ~ /_templ\.go$/ || file ~ /\.pb\.go$/) next
		pkg = file
		sub(/\/[^\/]*$/, "", pkg)
		if (pkg ~ /\/onnxpb$/ || pkg ~ /\/templates$/) next
		stmts[pkg] += $2
		if ($3 + 0 > 0) cov[pkg] += $2
	}
	END {
		for (pkg in stmts) {
			if (stmts[pkg] > 0) printf "%s %.2f\n", pkg, 100 * cov[pkg] / stmts[pkg]
		}
	}
' "$PROFILE" | sort)"

case "$MODE" in
	--write)
		mkdir -p "$(dirname "$BASELINE")"
		printf '%s\n' "$current" > "$BASELINE"
		echo "Coverage baseline written to $BASELINE"
		;;
	--check)
		if [ ! -f "$BASELINE" ]; then
			echo "Coverage baseline not found: $BASELINE (run 'make coverage-baseline')" >&2
			exit 1
		fi
		fail=0
		while read -r pkg cov; do
			base="$(awk -v p="$pkg" '$1 == p { print $2 }' "$BASELINE")"
			if [ -z "$base" ]; then
				printf 'NEW:      %-40s %6s%%\n' "$pkg" "$cov"
				continue
			fi
			if awk -v cov="$cov" -v base="$base" 'BEGIN { exit (cov + 0 < base + 0 - 0.01) ? 0 : 1 }'; then
				printf 'REGRESS:  %-40s %6s%% < baseline %s%%\n' "$pkg" "$cov" "$base"
				fail=1
			else
				printf 'OK:       %-40s %6s%% >= baseline %s%%\n' "$pkg" "$cov" "$base"
			fi
		done <<< "$current"
		if [ "$fail" -ne 0 ]; then
			echo "Coverage trend check FAILED." >&2
			exit 1
		fi
		echo "Coverage trend check passed."
		;;
	*)
		echo "Usage: $0 [--write|--check] [baseline_file]" >&2
		exit 2
		;;
esac
