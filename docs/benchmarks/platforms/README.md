# Platform Performance Baselines

Each file `<GOOS>-<GOARCH>.txt` in this directory records the median benchmark baseline (`ns/op`, `B/op`, `allocs/op` over 3 runs) measured on that native target platform, with the Go version, CPU model, commit SHA, and benchtime recorded in the header.

## Committed Baselines

| Platform | File | Source |
|---|---|---|
| `linux/amd64` | `linux-amd64.txt` | Measured on 12th Gen Intel Core i7-12650H (Go 1.27.5) |

Native CI jobs (`cross-platform-native` on `ubuntu-latest`, `macos-latest`, `windows-latest`, and `metal-build` on `macos-latest`) regenerate per-platform baselines and upload them as `platform-baseline-<target>` artifacts using `scripts/record-platform-baseline.sh` so baseline files can be committed from native runners without cross-architecture distortion.

## Regenerating a Platform Baseline

Run natively on the target machine (`linux/amd64`, `linux/arm64`, `darwin/amd64`, `darwin/arm64`, or `windows/amd64` via Git Bash):

```bash
bash scripts/record-platform-baseline.sh
```

To verify the gate against that platform baseline locally:

```bash
BENCH_BASELINE=docs/benchmarks/platforms/$(go env GOOS)-$(go env GOARCH).txt make bench-regression
```
