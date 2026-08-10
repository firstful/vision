# vision

Unified vision-model service for **vision.ffilt.us** — SPEC-VISION-API
implemented and deployed (2026-08-10).

One stable HTTP API answers four questions about an image — `describe`,
`kind`, `query`, `detect` — while the underlying model provider
(Moondream2 via llama.cpp worker, Gemini Flash, GPT-4o, ...) is swappable
behind it.

## Contents

- `SPEC-VISION-API.md` — the single authoritative contract. **Implement this.**
- `reference/` — the reference client (`client.py`) + capability vocabulary (`backend.py`).
- `docs/WORKER-MOONDREAM-LLAMACPP.md` — a backing-provider runbook (service-internal, not the contract).
- `service/` — **the implementation**: FastAPI app implementing the contract
  (contract v2, live 2026-08-10) + contract tests (`service/test_contract.py`,
  fake OpenAI-compatible worker, no model needed).
- `worker/` — Moondream2 llama.cpp worker: Dockerfile + entrypoint
  (official prebuilt Vulkan llama-server tar, GGUF download + Q4_K_M
  quantize on first start).
- `.gitea/workflows/build.yml` — CI via `reeds/ci-pipelines`
  `build-python.yml` (pushes `reeds/vision` + `reeds/vision-worker`).

## Quick summary

- `POST /v1/describe`, `/v1/kind`, `/v1/query`, `/v1/detect` — the only API.
- Images travel as base64 `data:` URIs in the `image` field.
- Default model id: `moondream2`.
- Service: ns `vision`, `vision.ffilt.us` (LAN-only via Cf-Connecting-Ip gate).
- Worker: ns `vision`, node-pinned to reed-a320ms2h (RX 470 Vulkan), models
  on hostPath (local disk, not NFS).
- Self-signed TLS; consumers use `verify=False` (same CA as `llm.ffilt.us`).

See `SPEC-VISION-API.md` for the full contract and acceptance checklist.

