"""Florence-2 vision worker — the single model behind vision.ffilt.us.

All capabilities on one model (SPEC-VISION-API contract v2):

    POST /describe {"image": <data URI>}                    -> {"text": ...}
    POST /kind     {"image": <data URI>}                    -> {"kind": "photo"|"screenshot"|"document"}
    POST /query    {"image": <data URI>, "question": ...}   -> {"answer": ...}
    POST /detect   {"image": <data URI>, "object": ...}     -> {"objects": [{x1,y1,x2,y2}, ...]}

Moondream2 was dropped 2026-08-10 (operator direction): the llama.cpp GGUF
cannot free-form detect — every detect prompt returns prose, never
object(x1,y1,x2,y2). The reference moondream2 detect uses structured decoding
with a special tokenizer the GGUF lacks. Florence-2 (<OD>, open-vocabulary)
is the spec matrix's detect-capable provider and covers the other three
capabilities too (<DETAILED_CAPTION>, <VQA>, heuristic kind).

Coordinates are PIXELS, top-left origin (spec §4), in the downscaled
(<=1024px) image space — the same space the UI overlays boxes on.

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
    "stool": ["chair", "stool", "seat"],
    "sofa": ["couch", "sofa"],
    "couch": ["sofa", "couch"],
    "tv": ["tv", "television", "screen", "monitor"],
    "cell phone": ["cell phone", "phone", "mobile"],
    "potted plant": ["potted plant", "plant"],
    "can": ["can", "tin", "tin can", "paint can", "bucket", "container", "canister", "spray can", "jar", "cup", "pot"],
    "app icons": ["app icons", "app icon", "icons", "icon", "apps", "app"],
    "icon": ["icon", "icons", "app icon", "app icons", "apps", "app"],
    "bottle": ["bottle", "jar", "can", "container", "vase"],
    "cup": ["cup", "mug", "glass", "can"],
    "chair": ["chair", "stool", "seat", "bench"],
}

# Extra OVD phrasings to try when the user's exact word finds nothing.
PROMPT_VARIANTS = {
    "can": ["can", "paint can", "bucket", "tin can", "container"],
    "app icons": ["app icons", "icons", "app icon", "apps"],
    "icon": ["icon", "app icon", "icons"],
}

app = FastAPI(title="vision-florence-worker", docs_url=None, redoc_url=None, openapi_url=None)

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


def _decode(uri: str) -> Image.Image | None:
    m = _DATA_URI_RE.match(uri.strip())
    if not m:
        return None
    try:
        img = Image.open(io.BytesIO(base64.b64decode(m.group(2)))).convert("RGB")
    except Exception:
        return None
    w, h = img.size
    longest = max(w, h)
    if longest > MAX_EDGE:
        s = MAX_EDGE / longest
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return img


def _generate(img: Image.Image, prompt: str, task: str, max_new_tokens: int = 1024) -> dict:
    """One Florence-2 forward pass; returns the parsed answer dict."""
    import torch

    inputs = _processor(text=prompt, images=img, return_tensors="pt")
    with torch.no_grad():
        gen = _model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=3,
        )
    text = _processor.batch_decode(gen, skip_special_tokens=False)[0]
    return _processor.post_process_generation(text, task=task, image_size=img.size)


def _match(label: str, obj: str) -> bool:
    """Label matches the requested object (case-insensitive substring + synonyms)."""
    l = (label or "").lower().strip()
    o = obj.strip().lower()
    if not o:
        return False
    if o in l or l in o:
        return True
    for syn in SYNONYMS.get(o, []):
        if syn in l:
            return True
    # word-token overlap ("paint can" vs "can of paint")
    lw, ow = set(l.split()), set(o.split())
    if lw & ow:
        return True
    return False


def _ok_box(b, w, h) -> bool:
    """Reject degenerate/sliver boxes (the model emits zero-area edge
    artifacts — seen as polygons when it finds nothing)."""
    try:
        x1, y1, x2, y2 = (round(float(v)) for v in b)
    except (TypeError, ValueError):
        return False
    bw, bh = x2 - x1, y2 - y1
    if bw < 3 or bh < 3:
        return False
    if bw * bh < 25:
        return False
    # near-edge sliver: box hugging a border with sub-2% extent
    if (x1 < 2 and x2 < 2) or (y1 < 2 and y2 < 2):
        return False
    if (x2 > w - 2 and x1 > w - 2) or (y2 > h - 2 and y1 > h - 2):
        return False
    return True


def _detect(img: Image.Image, obj: str) -> list[dict]:
    if _model is None:
        return []
    with _lock:  # serialize generate() on the single CPU model
        hits = []
        seen = set()
        # Specific-object pass: <OPEN_VOCABULARY_DETECTION>{phrase} (the <OD>
        # token asserts "only token in the text" — it is all-objects only).
        # Try the user's exact word first, then common phrasings — the model
        # echoes the prompt label, so a near-synonym prompt can fire its
        # detector when the exact word doesn't (e.g. "paint can" vs "can").
        phrases = [obj] + [p for p in PROMPT_VARIANTS.get(obj.lower().strip(), []) if p.lower() != obj.lower().strip()]
        for phrase in phrases[:4]:
            if len(hits):
                break
            task = "<OPEN_VOCABULARY_DETECTION>"
            parsed = _generate(img, f"{task}{phrase}", task)
            od = parsed.get(task) or {}
            bboxes = od.get("bboxes") or []
            labels = od.get("labels") or od.get("bboxes_labels") or []
            for b, l in zip(bboxes, labels):
                if not _match(l, obj) or not _ok_box(b, img.width, img.height):
                    continue
                key = (round(float(b[0])), round(float(b[1])), round(float(b[2])), round(float(b[3])))
                if key in seen:
                    continue
                seen.add(key)
                hits.append((b, l))
        log_detect(obj, phrases, "ovd", [(l, b) for b, l in hits])
        if not hits:
            # Fallback: <OD> all-objects, filtered by label match.
            parsed = _generate(img, "<OD>", "<OD>")
            od = parsed.get("<OD>") or {}
            bboxes, labels = od.get("bboxes") or [], od.get("labels") or []
            for b, l in zip(bboxes, labels):
                if _match(l, obj) and _ok_box(b, img.width, img.height):
                    hits.append((b, l))
            log_detect(obj, ["<OD>"], "od", [(l, b) for b, l in hits])
    objects = []
    for bbox, _label in hits:
        try:
            x1, y1, x2, y2 = (round(float(v)) for v in bbox)
        except (TypeError, ValueError):
            continue
        objects.append(
            {
                "x1": max(0, min(img.width, x1)),
                "y1": max(0, min(img.height, y1)),
                "x2": max(0, min(img.width, x2)),
                "y2": max(0, min(img.height, y2)),
            }
        )
    return objects


def log_detect(obj: str, prompts: list, stage: str, hits: list):
    """One-line request log for diagnosing 'no objects found' (kubectl logs)."""
    try:
        line = "detect obj=%r stage=%s prompts=%s hits=%s" % (
            obj, stage, prompts[:3], [(l, [round(float(v)) for v in b]) for l, b in hits[:5]])
        print(line, flush=True)
    except Exception:
        pass


def _describe(img: Image.Image) -> str:
    if _model is None:
        return ""
    with _lock:
        parsed = _generate(img, "<DETAILED_CAPTION>", "<DETAILED_CAPTION>", max_new_tokens=512)
    cap = parsed.get("<DETAILED_CAPTION>") or ""
    return cap.strip()


def _answer_question(img: Image.Image, question: str) -> str:
    if _model is None:
        return ""
    with _lock:
        parsed = _generate(img, f"<VQA>{question}", "<VQA>", max_new_tokens=256)
    ans = parsed.get("<VQA>") or ""
    return ans.strip()


def _kind(img: Image.Image) -> str:
    """Cheap heuristic: photo vs screenshot (no model call).

    Screenshots have very few unique colors + large uniform regions;
    photos have camera EXIF when available. Calibrated 2026-08-10:
    a photo thumbnail (128px) has ~12k unique colors; a synthetic UI
    screenshot has ~60. Threshold 2000 leaves wide margins both ways.
    """
    try:
        exif = img.getexif()
        if any(t in exif for t in (271, 272, 274, 305, 306)):  # Make/Model/Orientation
            return "photo"
    except Exception:
        pass
    small = img.copy()
    small.thumbnail((128, 128), Image.LANCZOS)
    try:
        colors = small.getcolors(maxcolors=1 << 24)
    except ValueError:
        colors = None
    unique = len(colors) if colors else 1 << 24
    if unique < 2000:
        return "screenshot"
    return "photo"


class ImageRequest(BaseModel):
    image: str


class QueryRequest(ImageRequest):
    question: str


class DetectRequest(ImageRequest):
    object: str


@app.post("/describe")
def describe(req: ImageRequest):
    img = _decode(req.image)
    if img is None:
        return JSONResponse(status_code=400, content={"error": {"message": "invalid image"}})
    return {"text": _describe(img)}


@app.post("/kind")
def kind(req: ImageRequest):
    img = _decode(req.image)
    if img is None:
        return JSONResponse(status_code=400, content={"error": {"message": "invalid image"}})
    return {"kind": _kind(img)}


@app.post("/query")
def query(req: QueryRequest):
    if not req.question.strip():
        return JSONResponse(status_code=400, content={"error": {"message": "question is required"}})
    img = _decode(req.image)
    if img is None:
        return JSONResponse(status_code=400, content={"error": {"message": "invalid image"}})
    return {"answer": _answer_question(img, req.question)}


@app.post("/detect")
def detect(req: DetectRequest):
    if not req.object.strip():
        return JSONResponse(status_code=400, content={"error": {"message": "object is required"}})
    img = _decode(req.image)
    if img is None:
        return JSONResponse(status_code=400, content={"error": {"message": "invalid image"}})
    return {"objects": _detect(img, req.object)}
