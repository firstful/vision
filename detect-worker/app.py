"""Florence-2 detect worker — real bounding-box object detection for vision.ffilt.us.

Moondream2 via llama.cpp cannot do free-form detection (verified live 2026-08-10:
every detect prompt returns prose, never `object(x1,y1,x2,y2)` — the reference
moondream2 detect uses structured decoding with a special tokenizer that the
GGUF build lacks). The SPEC-VISION-API capability matrix lists Florence-2 as the
detect-capable provider, so /v1/detect routes here (VISION_DETECT_BASE in the
api service).

One internal endpoint, mirroring the vision-worker pattern:

    POST /detect  {"image": "<data:image/jpeg;base64,...>", "object": "cat"}
    -> {"objects": [{"x1":..,"y1":..,"x2":..,"y2":..}, ...]}   # pixels, top-left

Strategy: try the object-specific prompt "<OD>{object}" first; if it yields no
boxes, run bare "<OD>" (all objects) and filter by label (substring + tiny
synonym map). Coordinates come from processor.post_process_generation with
image_size -> pixel space. Degrades to {"objects": []} — never raises.

Model is baked into the image at /opt/florence2 (snapshot_download at build
time) — no runtime download, no hostPath, nonroot.
"""

from __future__ import annotations

import io
import os
import threading

import base64
import re

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel

MODEL_DIR = os.environ.get("FLORENCE_MODEL_DIR", "/opt/florence2")
MAX_EDGE = int(os.environ.get("DETECT_MAX_EDGE", "1024"))

# Tiny label-synonym map: user's word -> labels Florence-2 may emit.
SYNONYMS = {
    "stool": ["chair", "stool"],
    "sofa": ["couch", "sofa"],
    "couch": ["sofa", "couch"],
    "tv": ["tv", "television", "screen", "monitor"],
    "cell phone": ["cell phone", "phone", "mobile"],
    "potted plant": ["potted plant", "plant"],
}

app = FastAPI(title="vision-detect-worker", docs_url=None, redoc_url=None, openapi_url=None)

_model = None
_processor = None
_lock = threading.Lock()

_DATA_URI_RE = re.compile(r"^data:(image/(?:jpeg|png));base64,([A-Za-z0-9+/=\s]+)$")


def _load():
    """Load Florence-2 once (baked model dir). Called at startup."""
    global _model, _processor
    from transformers import AutoModelForCausalLM, AutoProcessor

    _processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True)
    _model.eval()


@app.on_event("startup")
def _startup():
    _load()


@app.get("/health")
def health():
    return {"status": "ok", "model": "florence-2" if _model is not None else "loading"}


def _match(label: str, obj: str) -> bool:
    """Label matches the requested object (case-insensitive substring + synonyms)."""
    l = (label or "").lower()
    o = obj.strip().lower()
    if not o:
        return False
    if o in l or l in o:
        return True
    for syn in SYNONYMS.get(o, []):
        if syn in l:
            return True
    return False


def _run_detect(img: Image.Image, prompt: str) -> list:
    """One Florence-2 <OD> pass; returns [(bbox, label)] in pixel coords."""
    import torch

    inputs = _processor(text=prompt, images=img, return_tensors="pt")
    with torch.no_grad():
        gen = _model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            do_sample=False,
            num_beams=3,
        )
    text = _processor.batch_decode(gen, skip_special_tokens=False)[0]
    parsed = _processor.post_process_generation(text, task="<OD>", image_size=img.size)
    od = parsed.get("<OD>") or {}
    bboxes = od.get("bboxes") or []
    labels = od.get("labels") or []
    return list(zip(bboxes, labels))


def _detect(image_data_uri: str, obj: str) -> list[dict]:
    if _model is None:
        return []
    m = _DATA_URI_RE.match(image_data_uri.strip())
    if not m:
        return []
    try:
        img = Image.open(io.BytesIO(base64.b64decode(m.group(2)))).convert("RGB")
    except Exception:
        return []
    w, h = img.size
    longest = max(w, h)
    if longest > MAX_EDGE:
        s = MAX_EDGE / longest
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)

    with _lock:  # serialize generate() on the single CPU model
        hits = [(b, l) for b, l in _run_detect(img, f"<OD>{obj}") if _match(l, obj)]
        if not hits:
            hits = [(b, l) for b, l in _run_detect(img, "<OD>") if _match(l, obj)]

    objects = []
    for bbox, _label in hits:
        try:
            x1, y1, x2, y2 = (round(float(v)) for v in bbox)
        except (TypeError, ValueError):
            continue
        objects.append(
            {
                "x1": max(0, x1),
                "y1": max(0, y1),
                "x2": min(img.width, x2),
                "y2": min(img.height, y2),
            }
        )
    return objects


class DetectRequest(BaseModel):
    image: str
    object: str


@app.post("/detect")
def detect(req: DetectRequest):
    if not req.object.strip():
        return JSONResponse(status_code=400, content={"error": {"message": "object is required"}})
    return {"objects": _detect(req.image, req.object)}
