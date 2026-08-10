"""Reference client for the vision.ffilt.us capability API (SPEC-VISION-API).

Mirrors the live consumer (vision.VisionServiceModel). Implements the same
`VisionBackend` interface as `backend.py`. Best-effort: every method
degrades ("", "unknown", []) rather than raising.

Env: VISION_BASE (default https://vision.ffilt.us), VISION_MODEL (default
"moondream2"), VISION_API_KEY (optional Bearer), VISION_TIMEOUT (30s).
"""

import base64
import io
import os

from backend import VisionBackend, kind_question, parse_kind

DEFAULT_BASE = os.environ.get("VISION_BASE", "https://vision.ffilt.us")
DEFAULT_MODEL = os.environ.get("VISION_MODEL", "moondream2")


def _data_url(image, fmt="JPEG", quality=85):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format=fmt, quality=quality)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class VisionServiceModel(VisionBackend):
    name = "vision.ffilt.us"
    capabilities = frozenset(("describe", "kind", "query"))

    def __init__(self, base=DEFAULT_BASE, model=DEFAULT_MODEL):
        import requests

        self._requests = requests
        self.base = base.rstrip("/")
        self.model = model
        self.timeout = float(os.environ.get("VISION_TIMEOUT", "30"))
        self._session = requests.Session()
        key = os.environ.get("VISION_API_KEY")
        if key:
            self._session.headers["Authorization"] = f"Bearer {key}"

    def ping(self):
        try:
            return bool(self._session.get(
                f"{self.base}/v1/models", timeout=2.0).ok)
        except Exception:
            return False

    def describe(self, image):
        return self._call("describe", image)["text"]

    def kind(self, image, text=""):
        return parse_kind(self._call("kind", image)["kind"])

    def query(self, image, question):
        return self._call("query", image, question=question)["answer"]

    def detect(self, image, obj):
        return self._call("detect", image, object=obj)["objects"]

    def release(self):
        if self._session is not None:
            self._session.close()
            self._session = None

    def _call(self, cap, image, question=None, object=None):
        url = f"{self.base}/v1/{cap}"
        payload = {"model": self.model, "image": _data_url(image)}
        if question is not None:
            payload["question"] = question
        if object is not None:
            payload["object"] = object
        try:
            resp = self._session.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception:
            if cap == "kind":
                return {"kind": "unknown"}
            if cap == "detect":
                return {"objects": []}
            return {"text": ""} if cap == "describe" else {"answer": ""}
