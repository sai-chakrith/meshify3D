"""
ar_stream.py
------------
Headless AR pipeline that runs in a background thread and exposes the latest
composited frame via a shared queue — ready to be consumed by an MJPEG HTTP
endpoint.

Compatible with ar_manipulator.py's internals (GestureDetector + Renderer3D)
but never opens a cv2 window.
"""

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from gesture_detector import GestureDetector, GestureMode
from renderer_3d import Renderer3D

# ---------------------------------------------------------------------------
# Re-use compositing helper from ar_manipulator
# ---------------------------------------------------------------------------

def _alpha_composite(bg: np.ndarray, fg_rgba: np.ndarray) -> np.ndarray:
    alpha = fg_rgba[:, :, 3:4].astype(np.float32) / 255.0
    fg    = fg_rgba[:, :, :3].astype(np.float32)
    bg_f  = bg.astype(np.float32)
    result = bg_f * (1.0 - alpha) + fg * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


_GESTURE_COLOR = {
    GestureMode.IDLE:      (120, 120, 120),
    GestureMode.ROTATE:    (50,  210,  90),
    GestureMode.SCALE:     (30,  130, 255),
    GestureMode.TRANSLATE: (255, 160,  30),
}

_GESTURE_LABEL = {
    GestureMode.IDLE:      "IDLE",
    GestureMode.ROTATE:    "ROTATE  (closed fist)",
    GestureMode.SCALE:     "SCALE   (pinch + move up/down)",
    GestureMode.TRANSLATE: "TRANSLATE  (index finger)",
}


def _draw_hud(frame: np.ndarray, gesture, renderer: Renderer3D,
              fps: float, sensitivity: float) -> np.ndarray:
    """Lightweight HUD overlay rendered onto the composited frame."""
    h, w = frame.shape[:2]

    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (380, 190), (10, 10, 10), cv2.FILLED)
    cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)

    color = _GESTURE_COLOR.get(gesture.mode, (200, 200, 200))
    label = _GESTURE_LABEL.get(gesture.mode, "UNKNOWN")

    def txt(text, x, y, scale=0.52, color=(200, 200, 200), thickness=1):
        cv2.putText(frame, text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    txt("AR 3D Manipulator", 10, 28, scale=0.72, color=(255, 255, 255), thickness=2)
    txt(f"Gesture : {label}",        10,  58, color=color, thickness=2)
    txt(f"Scale   : {renderer.scale:.2f}x",    10,  84)
    txt(f"Sensitivity : {sensitivity:.1f}",    10, 132)
    txt(f"Hands : {gesture.num_hands}    FPS : {fps:5.1f}", 10, 156)
    txt("Hands detected" if gesture.num_hands else "No hands",
        10, 180,
        color=(50, 230, 50) if gesture.num_hands else (60, 60, 230))

    bar = frame.copy()
    cv2.rectangle(bar, (0, h - 30), (w, h), (10, 10, 10), cv2.FILLED)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)
    txt("Gestures: fist=ROTATE  pinch+ud=SCALE  index=TRANSLATE",
        10, h - 8, scale=0.44, color=(180, 180, 180))

    return frame


# ---------------------------------------------------------------------------
# ARStreamer — the main class consumed by ui_server.py
# ---------------------------------------------------------------------------

class ARStreamer:
    """
    Background thread that captures webcam frames, runs gesture detection and
    3D rendering, and makes the latest composited frame available via
    ``get_jpeg()``.

    Usage
    -----
    >>> streamer = ARStreamer()
    >>> streamer.start(camera=0, model_path=None)
    >>> jpeg_bytes = streamer.get_jpeg()   # call repeatedly in your MJPEG loop
    >>> streamer.stop()
    """

    def __init__(self):
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._sensitivity: float = 1.2
        self._wireframe: bool = False
        self._reset_flag: bool = False
        self.running: bool = False
        self.fps: float = 0.0
        self.status: str = "stopped"

    # ------------------------------------------------------------------
    # Public control interface
    # ------------------------------------------------------------------

    def start(self, camera: int = 0, model_path: str | None = None,
              width: int = 640, height: int = 480,
              sensitivity: float = 1.2):
        if self.running:
            return
        self._stop_event.clear()
        self._sensitivity = sensitivity
        self._thread = threading.Thread(
            target=self._run,
            args=(camera, model_path, width, height),
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.running = False
        self.status = "stopped"
        self._latest_jpeg = None

    def get_jpeg(self) -> bytes | None:
        """Return the latest JPEG-encoded frame (bytes) or None."""
        with self._lock:
            return self._latest_jpeg

    def set_sensitivity(self, value: float):
        self._sensitivity = float(np.clip(value, 0.1, 5.0))

    def reset_transform(self):
        self._reset_flag = True

    def toggle_wireframe(self):
        self._wireframe = not self._wireframe

    # ------------------------------------------------------------------
    # Background thread
    # ------------------------------------------------------------------

    def _run(self, camera: int, model_path: str | None,
             width: int, height: int):
        self.running = True
        self.status = "starting"

        cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimize capture delay

        if not cap.isOpened():
            self.status = "error: cannot open camera"
            self.running = False
            return

        try:
            gesture_detector = GestureDetector(sensitivity=self._sensitivity)
            renderer         = Renderer3D(model_path=model_path)
        except Exception as e:
            self.status = f"error: {e}"
            cap.release()
            self.running = False
            return

        fps_counter  = 0
        fps_time     = time.perf_counter()
        frame_idx    = 0
        last_gesture = None
        last_annotated = None
        self.status  = "running"

        while not self._stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            frame_idx += 1

            # Handle reset flag
            if self._reset_flag:
                renderer.reset()
                self._reset_flag = False

            gesture_detector.sensitivity = self._sensitivity

            # Run MediaPipe on every 2nd frame using a half-size copy
            # (gesture changes are slow; halving resolution ~4x faster)
            if frame_idx % 2 == 0 or last_gesture is None:
                small = cv2.resize(frame, (w // 2, h // 2))
                gesture, annotated_small = gesture_detector.process(small)
                # Scale annotated landmarks back to full size
                last_annotated = cv2.resize(annotated_small, (w, h))
                last_gesture   = gesture
            else:
                gesture        = last_gesture
                last_annotated = frame.copy() if last_annotated is None else last_annotated

            annotated_frame = last_annotated
            renderer.apply_gestures(gesture)

            if self._wireframe:
                output = renderer.render_wireframe(w, h, annotated_frame)
            else:
                rendered_rgba = renderer.render(w, h)
                if rendered_rgba is not None:
                    output = _alpha_composite(annotated_frame, rendered_rgba)
                else:
                    output = renderer.render_wireframe(w, h, annotated_frame)

            # FPS
            fps_counter += 1
            now = time.perf_counter()
            if now - fps_time >= 0.5:
                self.fps    = fps_counter / (now - fps_time)
                fps_counter = 0
                fps_time    = now

            output = _draw_hud(output, gesture, renderer, self.fps, self._sensitivity)

            # Encode to JPEG (quality 60 keeps filesize small for HTTP streaming)
            ok, buf = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ok:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()

        cap.release()
        gesture_detector.close()
        self.running = False
        self.status = "stopped"
