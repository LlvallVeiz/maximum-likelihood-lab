.PHONY: test vet fmt demo run

test:
	go test ./...

vet:
	go vet ./...

fmt:
	gofmt -l .

demo:
	go run ./cmd/mle all

run: demo
