# Vision Service — API Contract

Authoritative spec for the **vision.ffilt.us** service. This document is the
single contract: implement this exactly. A consumer agent (doppelganger)
depends on it for image captioning and UI-element classification.

Status: **contract v2 — for implementation.**

---

## 1. Purpose

`vision.ffilt.us` is a **vision-model service** that answers four questions
about an image. It hides *which* model answers them (Moondream2, Gemini
Flash, GPT-4o, Florence-2, ...) behind one stable HTTP API, so consumers
swap providers by configuration and never by code.

This contract defines **one** API surface: the four capability endpoints in
§4. There is no second wire format. How the service reaches a provider
(OpenAI-compatible chat completions, Gemini REST, transformers) is an
internal implementation detail and invisible to consumers.

## 2. Base URL, transport, auth

| Item | Value |
|---|---|
| Base URL | `https://vision.ffilt.us` |
| TLS | Self-signed (same CA as `llm.ffilt.us`); consumers use `verify=False` |
| Proxy | Direct; no HTTP proxy |
| Auth | None by default. If enabled: `Authorization: Bearer <VISION_API_KEY>` |
| Content type | `application/json` (both directions) |

Consumers may reach the service over the LAN; do not depend on public DNS.

## 3. Image encoding

Every request carries an image as a base64 `data:` URI in the field named
`image`:

- `data:image/jpeg;base64,...` or `data:image/png;base64,...`
- The service MUST decode the URI itself and MUST NOT fetch URLs.
- PNG or JPEG; JPEG preferred by consumers (smaller for screenshots).
- The service SHOULD downscale large images (vision models cap around
  384–1024 px); this is invisible to consumers.

## 4. Capability endpoints (the contract)

Four `POST` endpoints, each with `model` + `image`, returning plain text.
`model` defaults to `florence-2` when omitted (2026-08-10: the service now
runs a single model — Florence-2-base-ft — for every capability; Moondream2
was dropped because it cannot free-form detect).

### `POST /v1/describe`

Dense caption of the whole image.

Request:
```json
{ "model": "florence-2", "image": "data:image/jpeg;base64,/9j/..." }
```
Response:
```json
{ "model": "florence-2", "text": "A login form with username and password fields." }
```

### `POST /v1/kind`

Classify a UI element crop into exactly one of:
`button`, `link`, `input`, `image`, `unknown`.

Request:
```json
{ "model": "florence-2", "image": "data:image/jpeg;base64,..." }
```
Response:
```json
{ "model": "florence-2", "kind": "button" }
```

### `POST /v1/query`

Free-form visual question.

Request:
```json
{ "model": "florence-2", "image": "data:image/jpeg;base64,...", "question": "What is the page title?" }
```
Response:
```json
{ "model": "moondream2", "answer": "Welcome" }
```

### `POST /v1/detect`

Bounding boxes for an object type — **the flagship capability** (operator
priority 2026-08-10). Open-vocabulary: any object name ("stool", "chair",
"cat"). Backends without a box endpoint return `[]`.

Request:
```json
{ "model": "florence-2", "image": "data:image/jpeg;base64,...", "object": "person" }
```
Response:
```json
{ "model": "florence-2", "objects": [{"x1": 10, "y1": 20, "x2": 100, "y2": 200}] }
```

Coordinates are pixels in the decoded image, top-left origin.

## 5. Semantics

- `kind` is implemented without a model call: a color-palette heuristic
  (photo vs screenshot; calibrated 2026-08-10 — screenshots have <2000
  unique colors at 128px, photos ~12k) plus camera EXIF when present.
- `describe` and `query` may return empty text `""` on failure; they MUST
  not raise.
- `detect` degrades to `[]` on providers without a box endpoint (and when
  the worker is unreachable).
- Response `model` echoes the model id that served the request.

## 6. `GET /v1/models`

```json
{
  "object": "list",
  "data": [{
    "id": "moondream2",
    "object": "model",
    "created": 0,
    "owned_by": "vision.ffilt.us"
  }]
}
```

- At least one model must be advertised; the default id is **`moondream2`**
  (what consumers request). Additional ids (e.g. `gemini-2.5-flash`) are
  encouraged.
- The service should reflect provider capability in the model object (e.g.
  a `capabilities` array: `["describe","kind","query"]`), but consumers
  must not require it.

## 7. Error handling

- `400` — malformed JSON, missing `image`, undecodable base64.
- `404` — unknown `model` or route.
- `500` — provider failure. Body: `{"error": {"message": "..."}}`.
- The service SHOULD cap provider latency (e.g. 60s) and return `504`/`500`
  instead of hanging.

## 8. Provider capability matrix (service-internal)

| Provider | describe | kind | query | detect |
|---|---|---|---|---|
| **Florence-2 (transformers) — DEPLOYED (single provider)** | ✓ | ✓ | ✓ | ✓ |
| Gemini Flash (native REST) | ✓ | ✓ | ✓ | ✗ |
| GPT-4o / gpt-4o-mini | ✓ | ✓ | ✓ | ✗ |
| ~~Moondream2 (llama.cpp/Vulkan)~~ — dropped 2026-08-10 | — | — | — | — |

Florence-2 serves all four capabilities (detect via `<OPEN_VOCABULARY_DETECTION>` /
`<OD>`, describe via `<DETAILED_CAPTION>`, query via `<VQA>`, kind via a
no-model heuristic). Moondream2 was removed because its llama.cpp GGUF cannot
free-form detect (every prompt returns prose; verified live 2026-08-10).

The service may route per-request or per-model; consumers never see this.
The four capability endpoints above are the only thing consumers depend on.

## 9. What the consumer (doppelganger) sends

The reference client in `reference/` mirrors the live
`vision.VisionServiceModel`. It:

1. `GET /v1/models` (2s timeout) — reachability probe.
2. `POST /v1/describe` or `/v1/kind` or `/v1/query` with a base64 data URI.
3. Reads `text` / `kind` / `answer` from the response.

It is best-effort: if the service is down it falls back to local OCR. It
never needs `detect` today.

## 10. Non-goals (v1)

- No chat-completions endpoint, no streaming, no `stream` semantics.
- No embeddings, audio, video.
- No function/tool calling.
- No persistent sessions/state.
- No image *generation*.

## 11. Acceptance checklist

- [ ] `GET /v1/models` returns at least `moondream2`.
- [ ] `POST /v1/describe` returns a dense caption for a sample screenshot.
- [ ] `POST /v1/kind` output is always one of: button, link, input, image, unknown.
- [ ] `POST /v1/query` answers a free-form question about an image.
- [ ] `POST /v1/detect` returns `[]` (or real boxes) without crashing.
- [ ] Unimplemented capabilities return `[]`/`""`, never an HTTP error.
- [ ] Reachable at `https://vision.ffilt.us` (self-signed TLS OK).
