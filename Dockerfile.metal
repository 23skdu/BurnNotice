# Dockerfile.metal packages native macOS (Darwin arm64 + amd64) Mach-O executables
# built with pure-Go cross-compilation (CGO_ENABLED=0) and verified for Mach-O magic.
#
# NOTE: Docker containers on macOS run inside a Linux VM and cannot directly execute
# Metal or Mach-O binaries. Use this image as a binary artifact (`docker build` then
# `docker create`/`docker cp`) to extract native macOS binaries, or build cgo-enabled
# Metal binaries directly on a macOS host (`make build`).

FROM golang:1.27.4-trixie AS builder

RUN apt-get update && apt-get install -y git ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /src

COPY go.mod go.sum ./
RUN go mod download

COPY . .

ARG VERSION=v0.9.3
ARG COMMIT_SHA=unknown

RUN mkdir -p /out && \
    CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -trimpath -buildvcs=false -ldflags="-s -w -X main.version=${VERSION} -X main.commit=${COMMIT_SHA}" \
        -o /out/darwin-arm64/burnnotice ./cmd/burnnotice && \
    CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -trimpath -buildvcs=false -ldflags="-s -w -X main.version=${VERSION} -X main.commit=${COMMIT_SHA}" \
        -o /out/darwin-arm64/burnnotice-dashboard ./cmd/dashboard && \
    CGO_ENABLED=0 GOOS=darwin GOARCH=amd64 go build -trimpath -buildvcs=false -ldflags="-s -w -X main.version=${VERSION} -X main.commit=${COMMIT_SHA}" \
        -o /out/darwin-amd64/burnnotice ./cmd/burnnotice && \
    CGO_ENABLED=0 GOOS=darwin GOARCH=amd64 go build -trimpath -buildvcs=false -ldflags="-s -w -X main.version=${VERSION} -X main.commit=${COMMIT_SHA}" \
        -o /out/darwin-amd64/burnnotice-dashboard ./cmd/dashboard && \
    # Verify 64-bit Mach-O magic (0xfeedfacf little-endian: cf fa ed fe) on every binary.
    for f in /out/darwin-*/*; do \
        magic="$(od -An -tx1 -N4 "$f" | tr -d ' \n')"; \
        if [ "$magic" != "cffaedfe" ]; then \
            echo "Not a 64-bit Mach-O binary: $f ($magic)" >&2; \
            exit 1; \
        fi; \
    done

FROM alpine:3.25

LABEL com.burnnotice.native-platform="darwin/arm64" \
      com.burnnotice.metal-artifact="native-macos-binaries" \
      org.opencontainers.image.description="BurnNotice native macOS Mach-O binaries (extract via docker cp; Metal runs natively on macOS)"

COPY --from=builder /out/darwin-arm64/burnnotice /out/darwin-arm64/burnnotice-dashboard /opt/burnnotice/darwin-arm64/
COPY --from=builder /out/darwin-amd64/burnnotice /out/darwin-amd64/burnnotice-dashboard /opt/burnnotice/darwin-amd64/

CMD ["/bin/sh", "-c", "ls -lh /opt/burnnotice/darwin-* && echo 'Extract binaries with docker cp; run natively on macOS for Metal support'"]
