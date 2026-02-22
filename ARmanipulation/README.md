# AR 3D Manipulator

Control a 3D model in real-time using your webcam and bare hands.  
Powered by **MediaPipe Hands** (gesture detection) + **pyrender** (offscreen 3D rendering) + **OpenCV** (AR compositing).

---

## Gesture Map

| Gesture | Action |
|---|---|
| ✋ **Open palm** – 1 hand | **ROTATE** — move hand left/right/up/down to spin the model |
| 🤏 **Pinch** – thumb + index tips close together | **SCALE** — spread to zoom in, pinch to zoom out |
| 🙌 **Two hands** – both visible | **TRANSLATE** — move both hands together to pan the model |
| ✊ Fist / no hands | **IDLE** — model stays put |

---

## Quick Start

```bash
# 1 — install deps (inside your meshify3D venv / conda env)
cd ARmanipulation
pip install -r requirements.txt

# 2 — run with default model (icosphere)
python ar_manipulator.py

# 3 — run with your own mesh
python ar_manipulator.py --model sample_models/your_file.obj

# 4 — extra options
python ar_manipulator.py --model mesh.ply --camera 1 --sensitivity 1.8
```

### All CLI Options

| Flag | Default | Description |
|---|---|---|
| `--model` / `-m` | `None` (icosphere) | Path to mesh file (`.obj`, `.ply`, `.stl`, `.glb`) |
| `--camera` / `-c` | `0` | Webcam index |
| `--sensitivity` / `-s` | `1.2` | Gesture speed multiplier |
| `--width` | `1280` | Camera capture width |
| `--height` | `720`  | Camera capture height |

---

## Keyboard Shortcuts (while window is open)

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `R` | Reset model transform (position, rotation, scale) |
| `S` | Save screenshot to `screenshots/` |
| `+` / `=` | Increase sensitivity by 0.2 |
| `-` | Decrease sensitivity by 0.2 |
| `W` | Toggle wireframe / shaded mode |

---

## File Structure

```
ARmanipulation/
├── ar_manipulator.py     ← main entry point
├── gesture_detector.py   ← MediaPipe hand tracking & gesture classification
├── renderer_3d.py        ← pyrender offscreen 3D renderer (+ OpenCV wireframe fallback)
├── requirements.txt
├── screenshots/          ← saved screenshots land here
└── sample_models/        ← drop your .obj / .ply / .stl files here
```

---

## How It Works

```
Webcam frame
    │
    ▼
cv2.flip()          ← mirror so hand movement feels natural
    │
    ▼
MediaPipe Hands     ← 21 landmarks per hand, up to 2 hands
    │
    ▼
GestureDetector     ← classifies ROTATE / SCALE / TRANSLATE / IDLE
    │                  computes per-frame delta (Δrotation, Δscale, Δtranslation)
    │                  EMA-smoothed to remove jitter
    ▼
Renderer3D          ← accumulates transform state
    │                  renders model offscreen via pyrender → RGBA image
    ▼
alpha_composite()   ← blends RGBA render over camera frame
    │
    ▼
draw_hud()          ← adds gesture label, scale, FPS, controls bar
    │
    ▼
cv2.imshow()
```

---

## Renderer Notes

- **Primary**: `pyrender` offscreen renderer — full lighting, materials, shadows.  
  Requires a GPU driver that exposes **OpenGL 3.3+** (any dedicated or integrated GPU on Windows/Linux/macOS).

- **Fallback**: If pyrender fails to initialise (headless server, no OpenGL), the app automatically switches to an **OpenCV wireframe projection** rendered directly on the camera frame.  
  Toggle manually with `W`.

---

## Supported Mesh Formats

Loaded via `trimesh`, which supports:

| Format | Extension |
|---|---|
| Wavefront | `.obj` |
| Stanford  | `.ply` |
| STL       | `.stl` |
| glTF 2.0  | `.glb`, `.gltf` |
| OFF       | `.off` |

The mesh is automatically **centred** at the origin and **normalised** to a 2-unit bounding box on load.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: mediapipe` | `pip install mediapipe` |
| `ModuleNotFoundError: pyrender` | `pip install pyrender PyOpenGL pyglet` |
| Black / empty 3D render | Your driver may not support OpenGL offscreen; press `W` to use wireframe |
| Camera not opening | Try `--camera 1` or `--camera 2` |
| Gestures too fast / slow | Adjust with `+` / `-` keys or `--sensitivity` flag |
| Hand not detected | Ensure good lighting and keep hand within frame |
