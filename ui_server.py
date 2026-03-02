"""
ui_server.py
------------
Flask backend for the Meshify3D UI.

Features
--------
  - Serves static/ui.html
  - POST /api/chat           → LLM answer (Gemini or Ollama via RAG)
  - GET  /api/ar/stream      → MJPEG live stream from ARStreamer
  - POST /api/ar/start       → Launch AR camera session
  - POST /api/ar/stop        → Terminate AR session
  - GET  /api/ar/status      → JSON status + fps
  - POST /api/ar/command     → reset | sensitivity | wireframe
  - POST /api/ar/upload      → Upload mesh file, reload AR with it

Run
---
  python ui_server.py
  python ui_server.py --port 5000 --host 0.0.0.0
"""

import os
import sys
import time
import argparse
import tempfile
import threading
from pathlib import Path

from flask import (
    Flask, request, jsonify, Response,
    send_from_directory, stream_with_context,
)
from flask_cors import CORS
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# Adjust sys.path to import from medical_llm
# ---------------------------------------------------------------------------
_REPO_ROOT   = Path(__file__).parent
_LLM_ROOT    = _REPO_ROOT / "Scripts" / "LLM" / "medical_llm"
_AR_ROOT     = _REPO_ROOT / "ARmanipulation"
_STATIC_ROOT = _REPO_ROOT / "static"

sys.path.insert(0, str(_LLM_ROOT))  # config, llm, rag
sys.path.insert(0, str(_AR_ROOT))   # ar_stream, gesture_detector, renderer_3d

# ---------------------------------------------------------------------------
# Lazy-import LLM components (allow server to start even without API keys)
# ---------------------------------------------------------------------------

_llm_provider    = None
_vision_provider = None
_retriever       = None
_llm_error       = None


def _init_llm():
    global _llm_provider, _vision_provider, _retriever, _llm_error
    try:
        from config import settings  # noqa: PLC0415
        from llm.gemini import GeminiProvider  # noqa: PLC0415
        from llm.gemini_vision import GeminiVisionProvider  # noqa: PLC0415
        from llm.ollama import OllamaProvider  # noqa: PLC0415
        from rag.retriever import Retriever  # noqa: PLC0415

        _retriever = Retriever()

        if settings.LLM_PROVIDER == "gemini":
            _llm_provider = GeminiProvider()
            try:
                _vision_provider = GeminiVisionProvider()
            except Exception:
                _vision_provider = None
        elif settings.LLM_PROVIDER == "ollama":
            _llm_provider = OllamaProvider()
        else:
            _llm_error = f"Unknown LLM_PROVIDER: {settings.LLM_PROVIDER}"

    except Exception as exc:
        _llm_error = str(exc)
        print(f"[LLM] Initialisation warning: {_llm_error}")


# Initialise in a background thread so the server starts immediately
threading.Thread(target=_init_llm, daemon=True).start()

# ---------------------------------------------------------------------------
# AR Streamer (lazy import — needs cv2 / mediapipe installed)
# ---------------------------------------------------------------------------

_ar_streamer = None
_ar_init_error: str = ""
_uploaded_model_path: str | None = None

try:
    from ar_stream import ARStreamer  # noqa: PLC0415
    _ar_streamer = ARStreamer()
    print(f"[AR] ARStreamer ready: {_ar_streamer}")
except BaseException as e:
    import traceback as _tb
    _ar_init_error = f"{type(e).__name__}: {e}"
    print(f"[AR] ARStreamer not available: {_ar_init_error}")
    _tb.print_exc()


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__, static_folder=str(_STATIC_ROOT))
CORS(app)

UPLOAD_FOLDER = _REPO_ROOT / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = {"obj", "ply", "stl", "glb", "gltf"}


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Static routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return send_from_directory(str(_STATIC_ROOT), "ui.html")


@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory(str(_STATIC_ROOT), filename)


# ---------------------------------------------------------------------------
# LLM Chat
# ---------------------------------------------------------------------------

@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Body (JSON): { "message": "...", "context": "..." (optional) }
    Returns:     { "answer": "...", "source": "llm|error" }
    """
    if _llm_error and _llm_provider is None:
        return jsonify({"answer": f"LLM not available: {_llm_error}", "source": "error"}), 503

    data      = request.get_json(force=True, silent=True) or {}
    question  = (data.get("message") or "").strip()
    extra_ctx = (data.get("context") or "").strip()

    if not question:
        return jsonify({"answer": "Please enter a question.", "source": "error"}), 400

    # Wait up to 10 s for LLM to initialise
    for _ in range(20):
        if _llm_provider is not None or _llm_error:
            break
        time.sleep(0.5)

    if _llm_provider is None:
        return jsonify({"answer": f"LLM not ready: {_llm_error or 'initialising...'}", "source": "error"}), 503

    combined_context = ""

    # RAG retrieval
    if _retriever:
        try:
            match = _retriever.find_best_match(question)
            if match:
                combined_context += (
                    f"Knowledge Base:\nQ: {match['question']}\nA: {match['answer']}\n\n"
                )
        except Exception:
            pass

    if extra_ctx:
        combined_context += f"Additional Context:\n{extra_ctx}\n"

    try:
        answer = _llm_provider.ask(question, combined_context)
        return jsonify({"answer": answer, "source": "llm"})
    except Exception as exc:
        return jsonify({"answer": f"LLM error: {exc}", "source": "error"}), 500


# ---------------------------------------------------------------------------
# AR — control endpoints
# ---------------------------------------------------------------------------

@app.route("/api/ar/start", methods=["POST"])
def ar_start():
    if _ar_streamer is None:
        return jsonify({"ok": False, "error": "AR module not available"}), 503

    data        = request.get_json(force=True, silent=True) or {}
    camera      = int(data.get("camera", 0))
    sensitivity = float(data.get("sensitivity", 1.2))
    model_path  = data.get("model_path") or _uploaded_model_path

    _ar_streamer.start(
        camera=camera,
        model_path=model_path,
        sensitivity=sensitivity,
        width=int(data.get("width", 640)),
        height=int(data.get("height", 480)),
    )
    return jsonify({"ok": True, "status": _ar_streamer.status})


@app.route("/api/ar/stop", methods=["POST"])
def ar_stop():
    if _ar_streamer is None:
        return jsonify({"ok": False, "error": "AR module not available"}), 503
    _ar_streamer.stop()
    return jsonify({"ok": True})


@app.route("/api/ar/status", methods=["GET"])
def ar_status():
    if _ar_streamer is None:
        return jsonify({"running": False, "status": f"AR module not available: {_ar_init_error}", "fps": 0})
    return jsonify({
        "running": _ar_streamer.running,
        "status":  _ar_streamer.status,
        "fps":     round(_ar_streamer.fps, 1),
    })


@app.route("/api/ar/command", methods=["POST"])
def ar_command():
    if _ar_streamer is None:
        return jsonify({"ok": False, "error": "AR module not available"}), 503

    data = request.get_json(force=True, silent=True) or {}
    cmd  = data.get("command", "")

    if cmd == "reset":
        _ar_streamer.reset_transform()
    elif cmd == "wireframe":
        _ar_streamer.toggle_wireframe()
    elif cmd == "sensitivity_up":
        _ar_streamer.set_sensitivity(_ar_streamer._sensitivity + 0.2)
    elif cmd == "sensitivity_down":
        _ar_streamer.set_sensitivity(_ar_streamer._sensitivity - 0.2)
    elif cmd == "sensitivity":
        val = data.get("value", 1.2)
        _ar_streamer.set_sensitivity(float(val))
    else:
        return jsonify({"ok": False, "error": f"Unknown command: {cmd}"}), 400

    return jsonify({"ok": True, "sensitivity": round(_ar_streamer._sensitivity, 1)})


@app.route("/api/ar/upload", methods=["POST"])
def ar_upload():
    global _uploaded_model_path

    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file part"}), 400

    f = request.files["file"]
    if f.filename == "" or not _allowed_file(f.filename):
        return jsonify({"ok": False, "error": "Invalid file type. Use .obj .ply .stl .glb"}), 400

    filename = secure_filename(f.filename)
    save_path = UPLOAD_FOLDER / filename
    f.save(str(save_path))
    _uploaded_model_path = str(save_path)

    # Restart AR with new model if currently running
    if _ar_streamer and _ar_streamer.running:
        cam         = 0
        sensitivity = _ar_streamer._sensitivity
        _ar_streamer.stop()
        time.sleep(0.5)
        _ar_streamer.start(camera=cam, model_path=_uploaded_model_path,
                           sensitivity=sensitivity)

    return jsonify({"ok": True, "filename": filename, "path": str(save_path)})


# ---------------------------------------------------------------------------
# AR — MJPEG stream
# ---------------------------------------------------------------------------

@app.route("/api/ar/stream")
def ar_stream():
    if _ar_streamer is None:
        return Response("AR not available", status=503)

    def _generate():
        boundary     = b"frame"
        _placeholder = _make_placeholder_jpeg()
        last_frame   = None

        while True:
            if _ar_streamer.running:
                frame = _ar_streamer.get_jpeg()
            else:
                frame = _placeholder

            if frame is None:
                frame = _placeholder

            # Only push a new multipart chunk when the frame actually changed
            if frame is not last_frame:
                last_frame = frame
                yield (
                    b"--" + boundary + b"\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame + b"\r\n"
                )
            else:
                time.sleep(0.005)  # 5 ms back-off when no new frame yet

    return Response(
        stream_with_context(_generate()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def _make_placeholder_jpeg() -> bytes:
    """Generate a small dark placeholder JPEG."""
    try:
        import numpy as np
        import cv2

        img = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(img, "AR Viewer", (220, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (80, 80, 80), 2, cv2.LINE_AA)
        cv2.putText(img, "Click 'Start AR' to launch the webcam feed",
                    (90, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
        _, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()
    except Exception:
        return b""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print(f"\n  Meshify3D UI Server")
    print(f"  Open → http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
