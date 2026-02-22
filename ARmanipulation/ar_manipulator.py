#!/usr/bin/env python
"""
ar_manipulator.py
-----------------
AR 3D Model Manipulator — MediaPipe hand-tracking + pyrender over webcam.

Gestures
--------
  Open palm (1 hand)   ──►  ROTATE     move hand left/right/up/down
  Pinch     (1 hand)   ──►  SCALE      spread fingers to zoom in, pinch to zoom out
  Two hands            ──►  TRANSLATE  move both hands together to pan

Keyboard controls
-----------------
  Q / ESC    quit
  R          reset transform to default
  S          save screenshot to ARmanipulation/screenshots/
  + / =      increase gesture sensitivity
  -          decrease gesture sensitivity
  W          toggle wireframe overlay

Usage
-----
  python ar_manipulator.py
  python ar_manipulator.py --model path/to/mesh.obj
  python ar_manipulator.py --model path/to/mesh.ply --camera 1 --sensitivity 1.5
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from gesture_detector import GestureDetector, GestureMode
from renderer_3d import Renderer3D


# ──────────────────────────────────────────────────────────────────────────────
# Colour / label maps
# ──────────────────────────────────────────────────────────────────────────────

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


# ──────────────────────────────────────────────────────────────────────────────
# Compositing
# ──────────────────────────────────────────────────────────────────────────────

def alpha_composite(bg: np.ndarray, fg_rgba: np.ndarray) -> np.ndarray:
    """
    Alpha-blend fg_rgba (RGBA uint8) over bg (BGR uint8).
    Returns BGR uint8.
    """
    alpha = fg_rgba[:, :, 3:4].astype(np.float32) / 255.0
    fg    = fg_rgba[:, :, :3].astype(np.float32)          # RGB
    bg_f  = bg.astype(np.float32)

    result = bg_f * (1.0 - alpha) + fg * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────────
# HUD overlay
# ──────────────────────────────────────────────────────────────────────────────

def draw_hud(frame: np.ndarray, gesture, renderer: Renderer3D,
             fps: float, sensitivity: float) -> np.ndarray:
    """Draw semi-transparent info panel and bottom controls bar."""
    h, w = frame.shape[:2]

    # ── top-left panel ────────────────────────────────────────────────────────
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (380, 190), (10, 10, 10), cv2.FILLED)
    cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)

    color = _GESTURE_COLOR[gesture.mode]
    label = _GESTURE_LABEL[gesture.mode]

    def txt(text, x, y, scale=0.52, color=(200, 200, 200), thickness=1):
        cv2.putText(frame, text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness,
                    cv2.LINE_AA)

    txt("AR 3D Manipulator", 10, 28, scale=0.72, color=(255, 255, 255), thickness=2)
    txt(f"Gesture : {label}",          10,  58, color=color, thickness=2)
    txt(f"Scale   : {renderer.scale:.2f}x",  10,  84)
    txt(f"Translate: ({renderer.translation[0]:.2f}, "
        f"{renderer.translation[1]:.2f})",  10, 108)
    txt(f"Sensitivity : {sensitivity:.1f}",  10, 132)
    txt(f"Hands : {gesture.num_hands}    FPS : {fps:5.1f}",  10, 156)
    txt("Hands detected" if gesture.num_hands else "No hands",
        10, 180, color=(50, 230, 50) if gesture.num_hands else (60, 60, 230))

    # ── bottom controls bar ───────────────────────────────────────────────────
    bar = frame.copy()
    cv2.rectangle(bar, (0, h - 30), (w, h), (10, 10, 10), cv2.FILLED)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)
    txt("Q/ESC=Quit   R=Reset   S=Screenshot   +/-=Sensitivity   W=Wireframe",
        10, h - 8, scale=0.44, color=(180, 180, 180))

    # ── scale vertical slider (right edge) ───────────────────────────────────
    if gesture.mode == GestureMode.SCALE:
        bar_h    = 200
        bar_x    = w - 30
        bar_top  = (h - bar_h) // 2
        # background track
        cv2.rectangle(frame, (bar_x, bar_top), (bar_x + 16, bar_top + bar_h),
                      (40, 40, 40), cv2.FILLED)
        # filled level proportional to scale (clamped 0.05–8.0 → 0–1)
        level = float(np.clip((renderer.scale - 0.05) / (8.0 - 0.05), 0, 1))
        fill_h = int(bar_h * level)
        cv2.rectangle(frame,
                      (bar_x, bar_top + bar_h - fill_h),
                      (bar_x + 16, bar_top + bar_h),
                      _GESTURE_COLOR[GestureMode.SCALE], cv2.FILLED)
        txt("ZOOM", bar_x - 8, bar_top - 10, scale=0.40, color=(200, 200, 200))
        txt("^up", bar_x - 4, bar_top + 18, scale=0.38, color=(180, 180, 180))

    return frame


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AR 3D Model Manipulator — MediaPipe + pyrender",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--model",    "-m", type=str,   default=None,
                        help="Path to 3D model file (.obj .ply .stl .glb). "
                             "Defaults to a built-in icosphere.")
    parser.add_argument("--camera",   "-c", type=int,   default=0,
                        help="Webcam index (default: 0).")
    parser.add_argument("--sensitivity", "-s", type=float, default=1.2,
                        help="Gesture sensitivity multiplier (default: 1.2).")
    parser.add_argument("--width",    type=int, default=1280,
                        help="Capture width  (default: 1280).")
    parser.add_argument("--height",   type=int, default=720,
                        help="Capture height (default: 720).")
    args = parser.parse_args()

    print("=" * 56)
    print("  AR 3D Model Manipulator")
    print("=" * 56)
    print(f"  Camera      : {args.camera}")
    print(f"  Model       : {args.model or 'default (icosphere)'}")
    print(f"  Sensitivity : {args.sensitivity}")
    print(f"  Resolution  : {args.width}x{args.height}")
    print()

    # ── open camera ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)   # CAP_DSHOW faster on Windows
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 60)

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {args.camera}.")
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Actual res  : {actual_w}x{actual_h}")

    # ── init components ───────────────────────────────────────────────────────
    gesture_detector = GestureDetector(sensitivity=args.sensitivity)
    renderer         = Renderer3D(model_path=args.model)

    sensitivity      = args.sensitivity
    wireframe_mode   = False
    screenshot_dir   = Path(__file__).parent / "screenshots"

    # FPS tracking
    fps           = 0.0
    fps_counter   = 0
    fps_time      = time.perf_counter()

    print()
    print("  Gestures:")
    print("    Closed fist          →  ROTATE    (move hand to spin bone)")
    print("    Pinch + move up/down →  SCALE     (up = zoom in, down = zoom out)")
    print("    Index finger point   →  TRANSLATE (move hand to pan)")
    print()
    print("  Running — press Q or ESC to quit.")
    print("=" * 56)

    # ── main loop ─────────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Frame capture failed.")
            break

        frame = cv2.flip(frame, 1)          # mirror so it feels natural
        h, w  = frame.shape[:2]

        # Detect gestures
        gesture_detector.sensitivity = sensitivity
        gesture, annotated_frame     = gesture_detector.process(frame)

        # Update renderer
        renderer.apply_gestures(gesture)

        # Render 3D model
        if wireframe_mode:
            output = renderer.render_wireframe(w, h, annotated_frame)
        else:
            rendered_rgba = renderer.render(w, h)
            if rendered_rgba is not None:
                output = alpha_composite(annotated_frame, rendered_rgba)
            else:
                # pyrender unavailable – fall back to wireframe automatically
                output = renderer.render_wireframe(w, h, annotated_frame)

        # FPS
        fps_counter += 1
        now = time.perf_counter()
        if now - fps_time >= 0.4:
            fps       = fps_counter / (now - fps_time)
            fps_counter = 0
            fps_time    = now

        # HUD
        output = draw_hud(output, gesture, renderer, fps, sensitivity)

        cv2.imshow("AR 3D Manipulator  |  Q to quit", output)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):          # Q or ESC
            break
        elif key == ord("r"):
            renderer.reset()
            print("[Reset] Transform cleared.")
        elif key == ord("s"):
            screenshot_dir.mkdir(exist_ok=True)
            ts   = time.strftime("%Y%m%d_%H%M%S")
            path = screenshot_dir / f"ar_{ts}.png"
            cv2.imwrite(str(path), output)
            print(f"[Screenshot] Saved → {path}")
        elif key in (ord("+"), ord("=")):
            sensitivity = min(5.0, round(sensitivity + 0.2, 1))
            print(f"[Sensitivity] {sensitivity:.1f}")
        elif key == ord("-"):
            sensitivity = max(0.1, round(sensitivity - 0.2, 1))
            print(f"[Sensitivity] {sensitivity:.1f}")
        elif key == ord("w"):
            wireframe_mode = not wireframe_mode
            mode_str = "wireframe" if wireframe_mode else "shaded AR"
            print(f"[Mode] {mode_str}")

    # ── cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    gesture_detector.close()
    cv2.destroyAllWindows()
    print("Bye!")


if __name__ == "__main__":
    main()
