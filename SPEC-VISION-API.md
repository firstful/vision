# Vision Service — API Contract

Authoritative spec for the **vision.ffilt.us** service. This document is the
contract: implement this exactly. A consumer agent (doppelganger) depends on
it for image captioning and UI-element classification.

Status: **contract v1 — for implementation.**

---

## 1. Purpose

`vision.ffilt.us` is a **vision-model service** that answers four questions
about an image. It hides *which* model answers them (Moondream2, Gemini
Flash, GPT-4o, Florence-2, ...) behind one stable HTTP API, so consumers
swap providers by configuration and never by code.

Consumers:
- The doppelganger desktop agent (`vision.OpenAICompatModel`) — primary.

## 2. Base URL, transport, auth

| Item | Value |
|---|---|
| Base URL | `https://vision.ffilt.us` |
| TLS | Self-signed (same CA as `llm.ffilt.us`); consumers use `verify=False` |
| Proxy | Direct; no HTTP proxy |
| Auth | None by default. If enabled, `Authorization: Bearer <VISION_API_KEY>` |
| Content type | `application/json` (both directions) |

Consumers may reach the service over the LAN; do not depend on public DNS.

## 3. Models

### `GET /v1/models`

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

- The service must always advertise at least one model.
- The default model id is **`moondream2`**. If you can only expose one, expose
  this id (it is what the reference client requests).
- Additional ids (e.g. `gemini-2.5-flash`) are allowed and encouraged.

## 4. Canonical wire format: OpenAI-compatible chat completions

The service MUST implement OpenAI-compatible
`POST /v1/chat/completions` with image support. This is the de-facto
standard for vision (llama.cpp, vLLM, Ollama, LiteLLM all speak it), so it
is the format consumers send.

### Request

```json
{
  "model": "moondream2",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "Describe this screen."},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}}
    ]
  }],
  "temperature": 0.1,
  "max_tokens": 128
}
```

Constraints the service MUST honor:
- `image_url.url` is a base64 `data:` URI (`data:image/png;base64,...` or
  `data:image/jpeg;base64,...`). The service MUST decode it, NOT fetch it.
- `temperature`, `max_tokens` may be absent (use sane defaults).
- The `content` array may contain only `text` and `image_url` parts, in any
  order. A message with no image part may be treated as an error.

### Response

```json
{
  "id": "chatcmpl-vision-1",
  "object": "chat.completion",
  "model": "moondream2",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "A login form with username and password fields."},
    "finish_reason": "stop"
  }]
}
```

Consumers read `choices[0].message.content` and nothing else. Keep this
exact shape.

## 5. Capability endpoints (unified/abstracted surface)

The chat-completions wire format is the interchange standard, but the
service SHOULD also expose the four capability endpoints below. These make
the abstraction explicit and let thin consumers avoid chat plumbing. Each
accepts a JSON body with `image` (base64 data URI) and returns plain text.

### `POST /v1/describe`

Dense caption of the whole image.

Request:
```json
{ "model": "moondream2", "image": "data:image/jpeg;base64,/9j/..." }
```
Response:
```json
{ "model": "moondream2", "text": "A login form with username and password fields." }
```

### `POST /v1/kind`

Classify a UI element crop into one of: `button`, `link`, `input`, `image`,
`unknown`.

Request:
```json
{ "model": "moondream2", "image": "data:image/jpeg;base64,..." }
```
Response:
```json
{ "model": "moondream2", "kind": "button" }
```

### `POST /v1/query`

Free-form visual question.

Request:
```json
{ "model": "moondream2", "image": "data:image/jpeg;base64,...", "question": "What is the page title?" }
```
Response:
```json
{ "model": "moondream2", "answer": "Welcome" }
```

### `POST /v1/detect`

Bounding boxes for an object type. **Optional** — only implement if a
backend supports it; otherwise return `[]`.

Request:
```json
{ "model": "moondream2", "image": "data:image/jpeg;base64,...", "object": "person" }
```
Response:
```json
{ "model": "moondream2", "objects": [{"x1": 10, "y1": 20, "x2": 100, "y2": 200}] }
```
Coordinates are pixels in the decoded image, top-left origin.

## 6. Error handling

- `400` — malformed JSON, missing `image`, undecodable base64.
- `404` — unknown `model` or route.
- `500` — provider failure. Response body should be
  `{"error": {"message": "..."}}`.
- Timeouts: service SHOULD cap provider latency (e.g. 60s) and return
  `504`/`500` instead of hanging.

## 7. Provider capability matrix

The service may route to any backend; declare what it can do. Capabilities:
`describe`, `kind`, `query`, `detect`.

| Provider | describe | kind | query | detect |
|---|---|---|---|---|
| Moondream2 (llama.cpp/Vulkan) | ✓ | ✓ | ✓ | ✓ |
| Gemini Flash (native REST) | ✓ | ✓ | ✓ | ✗ |
| GPT-4o / gpt-4o-mini | ✓ | ✓ | ✓ | ✗ |
| Florence-2 (transformers) | ✓ | ✓ | ✓ | ✓ |

- `kind` is always implemented on top of `query` with the fixed prompt:
  "Answer with exactly one word. What kind of user-interface element is
  this? Choose from: button, link, input field, image, other." and mapped
  to the 5-word vocabulary (`button`/`link`/`input`/`image`/`unknown`).
- `detect` degrades to `[]` on providers without a box endpoint.
- There is no audio/video/embedding support in this contract.

## 8. What the consumer (doppelganger) sends — implement against this

The reference client is in `reference/` (mirrors the live
`vision/OpenAICompatModel`). It:

1. `GET /v1/models` (2s timeout) — reachability probe.
2. `POST /v1/chat/completions` with `model: "moondream2"`, a single user
   message, `content: [text, image_url]`, `temperature: 0.1`,
   `max_tokens` 16 (`kind`) or 128 (`describe`/`query`).
3. Reads `choices[0].message.content`.

It is best-effort: if the service is down it falls back to local OCR. It
never needs `detect` today.

## 9. Non-goals (v1)

- No streaming (may be added later; consumers ignore `stream` today).
- No embeddings, audio, video.
- No function/tool calling.
- No persistent sessions/state.
- No image *generation*.

## 10. Acceptance checklist

- [ ] `GET /v1/models` returns at least `moondream2`.
- [ ] `POST /v1/chat/completions` (base64 image_url) returns the exact
      OpenAI-shaped response.
- [ ] `/v1/describe`, `/v1/kind`, `/v1/query` work with a sample screenshot.
- [ ] `kind` output is always one of: button, link, input, image, unknown.
- [ ] `detect` returns `[]` (or real boxes) without crashing.
- [ ] Reachable at `https://vision.ffilt.us` (self-signed TLS OK).
