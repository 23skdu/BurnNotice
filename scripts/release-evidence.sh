#!/usr/bin/env bash
# Generates a release evidence and security-provenance bundle for BurnNotice.
# Records version/commit/tag metadata, module dependency locks, unit/accuracy/oracle
# gate results, and strict gosec/govulncheck security reports with SHA-256 checksums.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT"

OUT_DIR="${1:-dist/evidence}"
mkdir -p "$OUT_DIR"

VERSION="${VERSION:-$(cat VERSION 2>/dev/null || echo unknown)}"
TAG="$(git describe --tags --exact-match HEAD 2>/dev/null || echo none)"
COMMIT_SHA="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
SHORT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
if git diff --quiet && git diff --cached --quiet; then
	DIRTY=false
else
	DIRTY=true
fi
TIMESTAMP="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
GO_VER="$(go version)"
OS_ARCH="$(uname -srm)"
CPU_MODEL="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 | xargs || echo unknown)"

DATASET_HASH="none"
if [ -d datasets ]; then
	DATASET_HASH="$(find datasets -type f -print0 2>/dev/null | sort -z | xargs -0 sha256sum 2>/dev/null | sha256sum | awk '{print $1}')"
fi

cat > "$OUT_DIR/manifest.json" <<EOF
{
  "project": "BurnNotice",
  "version": "$VERSION",
  "tag": "$TAG",
  "commit_sha": "$COMMIT_SHA",
  "short_sha": "$SHORT_SHA",
  "worktree_dirty": $DIRTY,
  "timestamp_utc": "$TIMESTAMP",
  "go_version": "$GO_VER",
  "os_arch": "$OS_ARCH",
  "cpu_model": "$CPU_MODEL",
  "dataset_sha256": "$DATASET_HASH"
}
EOF

echo "==> Verifying module checksums and recording dependency manifest..."
go mod verify > "$OUT_DIR/mod_verify.txt"
go list -m all > "$OUT_DIR/dependencies.txt"

echo "==> Running unit, accuracy, and oracle gates for evidence bundle..."
go test ./... > "$OUT_DIR/unit_tests.txt"
go test -run='Accuracy|Invariant|Cosine|Recall|Rank|Threshold|Calibration' ./... > "$OUT_DIR/accuracy_gate.txt"
go test -count=2 -run='Oracle|Golden|Determin' ./... > "$OUT_DIR/oracle_gate.txt"

if [ -f benchmark_results.txt ]; then
	cp benchmark_results.txt "$OUT_DIR/benchmark_results.txt"
fi

SUMS="manifest.json mod_verify.txt dependencies.txt unit_tests.txt accuracy_gate.txt oracle_gate.txt"

if [ -f benchmark_results.txt ]; then
	SUMS="$SUMS benchmark_results.txt"
fi

# Security gates: strict when tools are installed; release evidence must not hide findings.
GOSEC="${GOSEC:-$(command -v gosec 2>/dev/null || echo /home/rsd/go/bin/gosec)}"
GOVULNCHECK="${GOVULNCHECK:-$(command -v govulncheck 2>/dev/null || echo /home/rsd/go/bin/govulncheck)}"

if [ -x "$GOSEC" ]; then
	echo "==> Running gosec security scan..."
	"$GOSEC" -fmt=text -out="$OUT_DIR/gosec.txt" ./... > /dev/null 2>&1 || {
		cat "$OUT_DIR/gosec.txt" >&2
		echo "gosec reported issues; aborting evidence bundle" >&2
		exit 1
	}
	SUMS="$SUMS gosec.txt"
else
	echo "gosec not found; recording skip note" > "$OUT_DIR/gosec.txt"
	SUMS="$SUMS gosec.txt"
fi

if [ -x "$GOVULNCHECK" ]; then
	echo "==> Running govulncheck vulnerability scan..."
	if ! "$GOVULNCHECK" ./... > "$OUT_DIR/govulncheck.txt" 2>&1; then
		cat "$OUT_DIR/govulncheck.txt" >&2
		echo "govulncheck reported vulnerabilities; aborting evidence bundle" >&2
		exit 1
	fi
else
	echo "govulncheck not found" > "$OUT_DIR/govulncheck.txt"
fi
SUMS="$SUMS govulncheck.txt"

(
	cd "$OUT_DIR"
	# shellcheck disable=SC2086
	sha256sum $SUMS > SHA256SUMS
)

echo "Release evidence bundle written to $OUT_DIR"
