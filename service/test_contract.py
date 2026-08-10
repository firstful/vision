"""Contract tests for the vision service — run against a FAKE worker.

These validate the SPEC-VISION-API contract (status codes, response shapes,
degradation rules, error semantics) without needing a real vision model.
The fake worker is a tiny OpenAI-compatible chat-completions server.

Run:  python -m pytest service/test_contract.py -q
Env:  set VISION_WORKER_BASE to the fake worker before importing app.
"""

import base64
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ.setdefault("VISION_WORKER_BASE", "http://127.0.0.1:8899")
os.environ.setdefault("VISION_MODEL", "moondream2")

from fastapi.testclient import TestClient  # noqa: E402

import service.app as app  # noqa: E402
from reference.backend import KINDS  # noqa: E402

# ---------------------------------------------------------------------------
# Fake worker
# ---------------------------------------------------------------------------

FAKE_ANSWERS = {
    "Describe this image in detail.": "A login form with username and password fields.",
    "What is the page title?": "Welcome",
    # kind question — contains 'input field' so parse_kind maps to "input"
    None: "This is an input field.",
}

CALLS = []
DETECT_ANSWER = "person(0.1,0.2,0.3,0.4)"


class FakeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        CALLS.append(body)
        prompt = body["messages"][0]["content"][0]["text"]
        if "Detect " in prompt:
            answer = DETECT_ANSWER
        elif "kind of user-interface" in prompt:
            answer = "This is an input field."
        else:
            answer = FAKE_ANSWERS.get(prompt, "fallback answer")
        payload = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": body.get("model", "moondream2"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


_server = None
_thread = None


def setup_module():
    global _server, _thread
    _server = HTTPServer(("127.0.0.1", 8899), FakeHandler)
    _thread = threading.Thread(target=_server.serve_forever, daemon=True)
    _thread.start()


def teardown_module():
    if _server:
        _server.shutdown()


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _png_data_uri():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 30, 30)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


client = TestClient(app.app)
IMG = _png_data_uri()


def test_models_lists_moondream2():
    r = client.get("/v1/models")
    assert r.status_code == 200
    data = r.json()["data"]
    ids = [m["id"] for m in data]
    assert "moondream2" in ids
    assert data[0]["object"] == "model"
    assert data[0]["owned_by"] == "vision.ffilt.us"


def test_describe_returns_text():
    r = client.post("/v1/describe", json={"image": IMG})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "moondream2"
    assert "login form" in body["text"]


def test_kind_always_in_vocabulary():
    for _ in range(5):
        r = client.post("/v1/kind", json={"image": IMG})
        assert r.status_code == 200
        assert r.json()["kind"] in KINDS


def test_query_answers_question():
    r = client.post("/v1/query", json={"image": IMG, "question": "What is the page title?"})
    assert r.status_code == 200
    assert r.json()["answer"] == "Welcome"


def test_detect_returns_boxes_or_empty():
    r = client.post("/v1/detect", json={"image": IMG, "object": "person"})
    assert r.status_code == 200
    objects = r.json()["objects"]
    assert isinstance(objects, list)
    # fake worker returns person(0.1,0.2,0.3,0.4) on a 64x64 image
    if objects:
        b = objects[0]
        assert set(b) == {"x1", "y1", "x2", "y2"}
        assert b["x1"] >= 0 and b["x2"] <= 64


def test_400_missing_image():
    r = client.post("/v1/describe", json={})
    assert r.status_code == 400


def test_400_bad_base64():
    r = client.post("/v1/describe", json={"image": "data:image/jpeg;base64,not!valid"})
    assert r.status_code == 400


def test_400_bad_mime():
    r = client.post("/v1/describe", json={"image": "data:text/plain;base64,aGVsbG8="})
    assert r.status_code == 400


def test_404_unknown_model():
    r = client.post("/v1/describe", json={"model": "nonexistent", "image": IMG})
    assert r.status_code == 404
    assert "error" in r.json()


def test_404_unknown_route():
    r = client.post("/v1/nope", json={"image": IMG})
    assert r.status_code == 404


def test_query_requires_question():
    r = client.post("/v1/query", json={"image": IMG, "question": ""})
    assert r.status_code == 400


def test_detect_requires_object():
    r = client.post("/v1/detect", json={"image": IMG, "object": ""})
    assert r.status_code == 400
