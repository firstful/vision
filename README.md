# vision

Unified vision-model service contract for **vision.ffilt.us**.

One stable HTTP API answers four questions about an image — `describe`,
`kind`, `query`, `detect` — while the underlying model provider
(Moondream2, Gemini Flash, GPT-4o, ...) is swappable behind it.

## Contents

- `SPEC-VISION-API.md` — the authoritative contract. **Implement this.**
- `reference/` — the reference client (what consumers send/expect).

## Quick summary

- OpenAI-compatible `POST /v1/chat/completions` (base64 `image_url`) is the
  canonical wire format.
- `POST /v1/describe`, `/v1/kind`, `/v1/query`, `/v1/detect` are the
  abstracted capability endpoints.
- Default model id: `moondream2`.
- Self-signed TLS; consumers use `verify=False` (same CA as `llm.ffilt.us`).

See `SPEC-VISION-API.md` for the full contract and acceptance checklist.
