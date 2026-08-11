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

# --------------------------------------------------------------------------
# Config (env-driven; see Dockerfile + k8s Deployment)
# --------------------------------------------------------------------------

# Florence-2 worker: single provider for ALL capabilities (detect/describe/
# kind/query — see detect-worker/app.py). Moondream2 was dropped 2026-08-10
# per operator direction: it cannot free-form detect (prose, verified live)
# and Florence-2 covers every capability with real bounding boxes.
FLORENCE_BASE = os.environ.get("VISION_FLORENCE_BASE", "http://vision-detect-worker:8080")
# Extra model ids to advertise (all served by the same worker). Comma list.
EXTRA_MODELS = [m.strip() for m in os.environ.get("VISION_MODELS", "").split(",") if m.strip()]
# The default model consumers request (spec §3: defaults to florence-2).
DEFAULT_MODEL = os.environ.get("VISION_MODEL", "florence-2")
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
# Provider adapter — Florence-2 worker (single model, all capabilities)
# --------------------------------------------------------------------------

import httpx  # noqa: E402

_client: Optional[httpx.Client] = None


def _http() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(timeout=TIMEOUT)
    return _client


def _call_capability(cap: str, image_data_uri: str, question: str = "", obj: str = "") -> dict:
    """Forward one capability to the Florence-2 worker; degrade per spec §5/§11.

    Returns the response payload. Provider failures propagate as VisionError
    (500/504) per §7 — except kind/detect, which never fail hard (the worker
    always has a safe answer; transport errors degrade to defaults here).
    """
    payload: dict = {"image": image_data_uri}
    if cap == "query":
        payload["question"] = question
    if cap == "detect":
        payload["object"] = obj
    try:
        resp = _http().post(f"{FLORENCE_BASE}/{cap}", json=payload, timeout=90.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.TimeoutException:
        raise VisionError(504, f"provider timed out after {TIMEOUT:.0f}s")
    except httpx.HTTPStatusError as e:
        raise VisionError(500, f"provider error: HTTP {e.response.status_code}")
    except httpx.TransportError:
        if cap == "kind":
            return {"kind": "image"}
        if cap == "detect":
            return {"objects": []}
        raise VisionError(500, "provider unreachable")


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
