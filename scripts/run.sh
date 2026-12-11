#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
gofmt -l .
go vet ./...
go test ./...
go run ./cmd/mle all
