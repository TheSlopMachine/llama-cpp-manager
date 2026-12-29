FROM golang:1.22-bookworm AS build
WORKDIR /src
COPY go.mod ./
COPY *.go ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /llama-cpp-manager .

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=build /llama-cpp-manager /usr/local/bin/llama-cpp-manager
EXPOSE 8090
HEALTHCHECK --interval=10s --timeout=3s --retries=3 CMD ["/usr/local/bin/llama-cpp-manager", "health"]
ENTRYPOINT ["/usr/local/bin/llama-cpp-manager"]
