# llama-cpp-manager

Downloads, receives, inspects, and deletes GGUF models for the llm-router llama-cpp plugin.

The process listens on port 8090 and stores models under `/models`.

## Authentication

`GET /health` never requires a token. The health CLI and the container health check call that route without credentials.

Set `LLAMA_MANAGER_TOKEN` to require `Authorization: Bearer <token>` on every other route.

If `LLAMA_MANAGER_TOKEN` is empty, mutating routes (`POST`, `PUT`, `DELETE`) return 401. Read routes other than `/health` stay open so a missing token does not look like a dead manager. Writes fail closed.

## Downloads

Downloads must use HTTPS. The manager allows the same hosts as the plugin manifest:

- `huggingface.co`, `*.huggingface.co`
- `hf.co`, `*.hf.co`
- `s3.us-east-1.amazonaws.com`
- `s3.eu-west-3.amazonaws.com`

Each redirect is checked again. Hosts that resolve to private, loopback, or link-local addresses are rejected. The Hugging Face token is stripped when a redirect leaves a Hugging Face host.

Hugging Face jobs must include a 40-character commit SHA. The manager does not fall back to `main`.

Files land in a staging directory. An existing library entry is replaced only after inspect and hash succeed.

Upload and download refuse to start when the target size plus 256 MiB does not fit. `GET /disk` returns 500 if free space cannot be read.

## Runtime

The image still runs as root. The live models volume is created by the current root manager, so a non-root user would not be able to write it.

## Release

Push a `v*` tag. The workflow publishes `ghcr.io/<owner>/llama-cpp-manager:<tag>` for amd64 and arm64 and writes the digest to the run summary.
