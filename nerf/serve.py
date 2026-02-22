"""
Local NeRF inference server — bridges trained models with the Azure Functions chatbot.

Runs on your GPU machine and exposes a REST API.

Usage:
    python -m nerf serve --model checkpoint.ckpt --port 8765

Endpoints:
    GET  /health   — Health check + GPU status
    POST /render   — Render a single view or orbit
    POST /export   — Export mesh/pointcloud/splat
    POST /load     — Load a model checkpoint
    GET  /status   — Server status
"""

import json
import time
import logging
import argparse
import threading
import os
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional

logger = logging.getLogger(__name__)


class NerfServerState:
    """Shared state for the server."""

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.is_rendering = False
        self.last_render_time = 0
        self.render_count = 0
        self.lock = threading.Lock()

    def to_dict(self) -> dict:
        return {
            "model_loaded": self.model_path is not None,
            "model_path": self.model_path,
            "is_rendering": self.is_rendering,
            "last_render_time": self.last_render_time,
            "render_count": self.render_count,
        }


class NerfRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler for NeRF inference requests."""

    server_state: NerfServerState = None

    def do_GET(self):
        if self.path == "/health":
            self._handle_health()
        elif self.path == "/status":
            self._send_json(200, self.server_state.to_dict())
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        if self.path == "/render":
            self._handle_render(data)
        elif self.path == "/export":
            self._handle_export(data)
        elif self.path == "/load":
            self._handle_load(data)
        else:
            self._send_json(404, {"error": "Not found"})

    def _handle_health(self):
        try:
            from .utils.gpu_monitor import GPUMonitor
            monitor = GPUMonitor()
            status = monitor.get_status()
            gpu_info = {
                "gpu_name": status.name,
                "vram_total_mb": status.total_mb,
                "vram_used_mb": status.used_mb,
                "vram_free_mb": status.free_mb,
                "temperature_c": status.temperature_c,
            }
        except Exception:
            gpu_info = {"error": "GPU monitoring unavailable"}

        self._send_json(200, {"status": "healthy", "gpu": gpu_info, "server": self.server_state.to_dict()})

    def _handle_load(self, data: dict):
        model_path = data.get("model_path")
        if not model_path:
            self._send_json(400, {"error": "model_path required"})
            return
        if not Path(model_path).exists():
            self._send_json(404, {"error": f"Model not found: {model_path}"})
            return
        self.server_state.model_path = model_path
        logger.info(f"Model loaded: {model_path}")
        self._send_json(200, {"status": "loaded", "model_path": model_path})

    def _handle_render(self, data: dict):
        if self.server_state.model_path is None:
            self._send_json(400, {"error": "No model loaded. POST /load first."})
            return
        with self.server_state.lock:
            if self.server_state.is_rendering:
                self._send_json(429, {"error": "Render already in progress"})
                return
            self.server_state.is_rendering = True

        try:
            from .render import render_single_view, render_from_checkpoint
            mode = data.get("mode", "single")
            resolution = data.get("resolution", [512, 512])
            output_dir = data.get("output_dir", "/tmp/nerf_render")
            start = time.time()

            if mode == "single":
                result = render_single_view(
                    checkpoint_path=self.server_state.model_path,
                    output_path=os.path.join(output_dir, "render.png"),
                    azimuth=data.get("azimuth", 0.0),
                    elevation=data.get("elevation", 30.0),
                    resolution=tuple(resolution),
                )
            else:
                result = render_from_checkpoint(
                    checkpoint_path=self.server_state.model_path,
                    output_dir=output_dir, mode=mode,
                    num_frames=data.get("num_frames", 60),
                    resolution=tuple(resolution),
                )

            elapsed = time.time() - start
            self.server_state.last_render_time = elapsed
            self.server_state.render_count += 1

            self._send_json(200, {"status": "complete", "output": result, "render_time_seconds": round(elapsed, 2)})
        except Exception as e:
            logger.error(f"Render failed: {e}")
            self._send_json(500, {"error": str(e)})
        finally:
            self.server_state.is_rendering = False

    def _handle_export(self, data: dict):
        if self.server_state.model_path is None:
            self._send_json(400, {"error": "No model loaded. POST /load first."})
            return

        export_format = data.get("format", "mesh")
        output_dir = data.get("output_dir", "nerf_output")

        try:
            from .export import export_mesh, export_pointcloud, export_gaussian_splat, export_all

            if export_format == "all":
                result = export_all(self.server_state.model_path, output_dir)
            elif export_format == "mesh":
                result = export_mesh(self.server_state.model_path, output_dir,
                                     resolution=data.get("resolution", 256))
            elif export_format == "pointcloud":
                result = export_pointcloud(self.server_state.model_path, output_dir,
                                           num_points=data.get("num_points", 1000000))
            elif export_format == "splat":
                result = export_gaussian_splat(self.server_state.model_path, output_dir)
            else:
                self._send_json(400, {"error": f"Unknown format: {export_format}"})
                return

            self._send_json(200, {"status": "exported", "output": result})
        except Exception as e:
            logger.error(f"Export failed: {e}")
            self._send_json(500, {"error": str(e)})

    def _send_json(self, status: int, data: dict):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode())

    def log_message(self, fmt, *args):
        logger.info(f"{self.client_address[0]} - {fmt % args}")


def start_server(model_path: Optional[str] = None, host: str = "0.0.0.0", port: int = 8765):
    """Start the NeRF inference server."""
    state = NerfServerState(model_path)
    NerfRequestHandler.server_state = state

    server = HTTPServer((host, port), NerfRequestHandler)

    logger.info("=" * 60)
    logger.info("meshify3D NeRF Inference Server")
    logger.info("=" * 60)
    logger.info(f"  Listening: http://{host}:{port}")
    logger.info(f"  Model: {model_path or 'None (POST /load to set)'}")
    logger.info(f"  GPU target: RTX 4060 8GB")
    logger.info("")
    logger.info(f"  GET  /health   POST /load")
    logger.info(f"  GET  /status   POST /render")
    logger.info(f"                 POST /export")
    logger.info("=" * 60)

    try:
        from .utils.gpu_monitor import GPUMonitor
        GPUMonitor().log_status()
    except Exception:
        logger.warning("GPU monitoring unavailable")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.shutdown()


def main():
    parser = argparse.ArgumentParser(description="NeRF inference server")
    parser.add_argument("--model", help="Path to trained model checkpoint")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    start_server(model_path=args.model, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
