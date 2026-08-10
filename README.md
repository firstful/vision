# vision

Unified vision-model service contract for **vision.ffilt.us**.

One stable HTTP API answers four questions about an image — `describe`,
`kind`, `query`, `detect` — while the underlying model provider
(Moondream2, Gemini Flash, GPT-4o, ...) is swappable behind it.

## Contents

- `SPEC-VISION-API.md` — the single authoritative contract. **Implement this.**
- `reference/` — the reference client (`client.py`) + capability vocabulary (`backend.py`).
- `docs/WORKER-MOONDREAM-LLAMACPP.md` — a backing-provider runbook (service-internal, not the contract).

## Quick summary

- `POST /v1/describe`, `/v1/kind`, `/v1/query`, `/v1/detect` — the only API.
- Images travel as base64 `data:` URIs in the `image` field.
- Default model id: `moondream2`.
- Self-signed TLS; consumers use `verify=False` (same CA as `llm.ffilt.us`).

See `SPEC-VISION-API.md` for the full contract and acceptance checklist.
