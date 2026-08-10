"""Vision service — implements SPEC-VISION-API.md contract v2.

Four capability endpoints (/v1/describe, /v1/kind, /v1/query, /v1/detect)
plus GET /v1/models, behind one stable HTTP API. Provider-agnostic: the
backing model (Moondream2 via llama.cpp worker, Gemini, GPT-4o, ...) is
swapped by configuration (VISION_WORKER_BASE), never by code.

Best-effort by design: describe/query return "" and kind returns "unknown"
when the provider fails or returns empty output; detect degrades to [].
The service never raises on provider problems — it returns the degraded
value (200) or a structured error (400/404/500/504) per spec §7.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import re
from typing import Optional

import pathlib

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from PIL import Image
from pydantic import BaseModel

# The canonical capability vocabulary lives in the repo's reference/ module
# (shared with the reference client) — reuse, don't duplicate.
from reference.backend import KINDS, kind_question, parse_kind

# --------------------------------------------------------------------------
# Config (env-driven; see Dockerfile + k8s Deployment)
# --------------------------------------------------------------------------

WORKER_BASE = os.environ.get("VISION_WORKER_BASE", "http://vision-worker:8080")
WORKER_MODEL = os.environ.get("VISION_WORKER_MODEL", "moondream2")
# Extra model ids to advertise (all served by the same worker). Comma list.
EXTRA_MODELS = [m.strip() for m in os.environ.get("VISION_MODELS", "").split(",") if m.strip()]
# The default model consumers request (spec §3: defaults to moondream2).
DEFAULT_MODEL = os.environ.get("VISION_MODEL", "moondream2")
# Optional Bearer auth. If set, /v1/* requires Authorization: Bearer <key>.
API_KEY = os.environ.get("VISION_API_KEY") or None
# Provider latency cap (spec §7: SHOULD cap ~60s, return 504/500 not hang).
TIMEOUT = float(os.environ.get("VISION_TIMEOUT", "60"))
# Downscale large images to at most this edge (spec §3: models cap ~384-1024px).
MAX_EDGE = int(os.environ.get("VISION_MAX_EDGE", "1024"))

MODELS = [DEFAULT_MODEL] + [m for m in EXTRA_MODELS if m != DEFAULT_MODEL]
ALLOWED_MODELS = set(MODELS)

# data:image/jpeg;base64,... or data:image/png;base64,...
_DATA_URI_RE = re.compile(r"^data:(image/(?:jpeg|png));base64,([A-Za-z0-9+/=\s]+)$")
# Moondream2 detect output: person(0.1,0.2,0.3,0.4) — normalized coords.
_BOX_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9_ ]*)\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)")

app = FastAPI(title="vision.ffilt.us", docs_url=None, redoc_url=None, openapi_url=None)


# --------------------------------------------------------------------------
# Errors (spec §7)
# --------------------------------------------------------------------------

class VisionError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message


@app.exception_handler(RequestValidationError)
async def _validation_handler(request: Request, exc: RequestValidationError):
    # Contract §7: missing/malformed fields are 400, not FastAPI's default 422.
    return JSONResponse(status_code=400, content={"error": {"message": "malformed request: missing or invalid field"}})


@app.exception_handler(VisionError)
async def _vision_error_handler(request: Request, exc: VisionError):
    return JSONResponse(status_code=exc.status, content={"error": {"message": exc.message}})


@app.exception_handler(Exception)
async def _unexpected_handler(request: Request, exc: Exception):
    # Provider failures surface as 500 (spec §7). Never leak internals.
    return JSONResponse(status_code=500, content={"error": {"message": f"internal error: {type(exc).__name__}"}})


# --------------------------------------------------------------------------
# Image handling (spec §3)
# --------------------------------------------------------------------------

def decode_image(data_uri: str) -> tuple[Image.Image, str]:
    """Decode a data: URI into a PIL Image + its MIME type. 400 on any problem."""
    m = _DATA_URI_RE.match(data_uri.strip())
    if not m:
        raise VisionError(400, "image must be a data:image/jpeg;base64,... or data:image/png;base64,... URI")
    mime, b64 = m.group(1), m.group(2)
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise VisionError(400, "image base64 is undecodable")
    if not raw:
        raise VisionError(400, "image is empty")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        raise VisionError(400, "image is not a valid JPEG/PNG")
    return img, mime


def downscale(img: Image.Image) -> Image.Image:
    """Cap the longest edge at MAX_EDGE (spec §3: SHOULD downscale)."""
    w, h = img.size
    longest = max(w, h)
    if longest <= MAX_EDGE:
        return img
    scale = MAX_EDGE / longest
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def to_data_uri(img: Image.Image, mime: str = "image/jpeg") -> str:
    """Re-encode to a compact JPEG data URI for the provider."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------
# Provider adapter — OpenAI-compatible chat completions (llama.cpp worker)
# --------------------------------------------------------------------------

import httpx  # noqa: E402

_client: Optional[httpx.Client] = None


def _http() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(timeout=TIMEOUT)
    return _client


def _chat(prompt: str, image_data_uri: str) -> str:
    """One chat-completions round-trip to the worker. Raises on failure."""
    resp = _http().post(
        f"{WORKER_BASE}/v1/chat/completions",
        json={
            "model": WORKER_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_uri}},
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": 256,
        },
    )
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("message") or {}).get("content") or ""


def _call_capability(cap: str, image_data_uri: str, question: str = "", obj: str = "") -> dict:
    """Route one capability to the provider; degrade per spec §5/§11.

    Returns the response payload. Provider failures propagate as VisionError
    (500/504) per §7 — except the degraded defaults for kind/detect, which
    never fail hard (they always have a safe answer).
    """
    try:
        if cap == "describe":
            text = _chat("Describe this image in detail.", image_data_uri)
            return {"text": text}
        if cap == "query":
            answer = _chat(question, image_data_uri)
            return {"answer": answer}
        if cap == "kind":
            answer = _chat(kind_question(), image_data_uri)
            return {"kind": parse_kind(answer)}
        if cap == "detect":
            return {"objects": _detect_boxes(image_data_uri, obj)}
    except httpx.TimeoutException:
        raise VisionError(504, f"provider timed out after {TIMEOUT:.0f}s")
    except httpx.HTTPStatusError as e:
        raise VisionError(500, f"provider error: HTTP {e.response.status_code}")
    except httpx.TransportError as e:
        raise VisionError(500, f"provider unreachable: {type(e).__name__}")
    raise VisionError(500, f"unknown capability: {cap}")


# Florence-2 detect worker (real boxes; see detect-worker/app.py). Empty string
# keeps the legacy Moondream prompt fallback.
VISION_DETECT_BASE = os.environ.get("VISION_DETECT_BASE", "").rstrip("/")


def _detect_boxes(image_data_uri: str, obj: str) -> list[dict]:
    """Best-effort detect: prompt the model, parse obj(x1,y1,x2,y2) tokens.

    Moondream2 emits normalized (0-1) coordinates like
    'person(0.1,0.2,0.3,0.4)'. Convert to pixels, top-left origin (spec §4).
    Any parse failure degrades to [] (spec §5: detect degrades to []).
    """
    # Primary path: Florence-2 detect worker (open-vocabulary <OD>).
    # Moondream2 via llama.cpp cannot free-form detect (verified live 2026-08-10:
    # every detect prompt returns prose). The API degrades to [] if the worker
    # is unreachable, per spec §5 — the fallback below rarely fires.
    if VISION_DETECT_BASE:
        try:
            resp = _http().post(
                f"{VISION_DETECT_BASE}/detect",
                json={"image": image_data_uri, "object": obj},
                timeout=90.0,
            )
            resp.raise_for_status()
            return (resp.json() or {}).get("objects") or []
        except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.TransportError, ValueError):
            return []
    try:
        answer = _chat(f"Detect {obj} in this image. Answer with exactly one line: {obj}(x1,y1,x2,y2)", image_data_uri)
    except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.TransportError):
        return []
    if not answer:
        return []
    # Need pixel dimensions for normalized -> pixel conversion.
    m = _DATA_URI_RE.match(image_data_uri)
    try:
        img = decode_image(image_data_uri)[0]
        width, height = img.size
    except VisionError:
        return []
    boxes = []
    for match in _BOX_RE.finditer(answer):
        name = match.group(1).strip().lower()
        try:
            x1 = float(match.group(2))
            y1 = float(match.group(3))
            x2 = float(match.group(4))
            y2 = float(match.group(5))
        except ValueError:
            continue
        if obj and obj.lower() not in name:
            continue
        boxes.append(
            {
                "x1": max(0, round(x1 * width)),
                "y1": max(0, round(y1 * height)),
                "x2": min(width, round(x2 * width)),
                "y2": min(height, round(y2 * height)),
            }
        )
    return boxes


# --------------------------------------------------------------------------
# Request/response models
# --------------------------------------------------------------------------

class ImageRequest(BaseModel):
    model: str = DEFAULT_MODEL
    image: str


class QueryRequest(ImageRequest):
    question: str


class DetectRequest(ImageRequest):
    object: str


# --------------------------------------------------------------------------
# Auth (spec §2: None by default; optional Bearer)
# --------------------------------------------------------------------------

async def _auth(request: Request):
    if not API_KEY:
        return
    header = request.headers.get("Authorization", "")
    if header != f"Bearer {API_KEY}":
        raise VisionError(401, "unauthorized")


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "model": DEFAULT_MODEL}


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {
                "id": mid,
                "object": "model",
                "created": 0,
                "owned_by": "vision.ffilt.us",
                "capabilities": ["describe", "kind", "query", "detect"],
            }
            for mid in MODELS
        ],
    }


@app.post("/v1/describe", dependencies=[Depends(_auth)])
async def describe(req: ImageRequest):
    if req.model not in ALLOWED_MODELS:
        raise VisionError(404, f"unknown model: {req.model}")
    img, mime = decode_image(req.image)
    uri = to_data_uri(downscale(img), mime)
    return {"model": req.model, **_call_capability("describe", uri)}


@app.post("/v1/kind", dependencies=[Depends(_auth)])
async def kind(req: ImageRequest):
    if req.model not in ALLOWED_MODELS:
        raise VisionError(404, f"unknown model: {req.model}")
    img, mime = decode_image(req.image)
    uri = to_data_uri(downscale(img), mime)
    return {"model": req.model, **_call_capability("kind", uri)}


@app.post("/v1/query", dependencies=[Depends(_auth)])
async def query(req: QueryRequest):
    if req.model not in ALLOWED_MODELS:
        raise VisionError(404, f"unknown model: {req.model}")
    if not req.question.strip():
        raise VisionError(400, "question is required")
    img, mime = decode_image(req.image)
    uri = to_data_uri(downscale(img), mime)
    return {"model": req.model, **_call_capability("query", uri, question=req.question)}


@app.post("/v1/detect", dependencies=[Depends(_auth)])
async def detect(req: DetectRequest):
    if req.model not in ALLOWED_MODELS:
        raise VisionError(404, f"unknown model: {req.model}")
    if not req.object.strip():
        raise VisionError(400, "object is required")
    img, mime = decode_image(req.image)
    uri = to_data_uri(downscale(img), mime)
    return {"model": req.model, **_call_capability("detect", uri, obj=req.object)}


# --------------------------------------------------------------------------
# UI — playground page (mirrors llm.ffilt.us/ui, llm-gateway ui.html pattern)
# --------------------------------------------------------------------------

_UI_HTML = (pathlib.Path(__file__).resolve().parent / "ui.html").read_text(encoding="utf-8")


@app.get("/", include_in_schema=False)
async def index():
    return RedirectResponse("/ui", status_code=307)


@app.get("/ui", include_in_schema=False)
async def ui():
    return HTMLResponse(_UI_HTML)
