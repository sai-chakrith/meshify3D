# OpenNeRF / Nerfacto Integration

> Neural Radiance Fields as an alternative 3D backend for the Cervical Spine CT pipeline.

---

## Table of Contents

1. [Overview](#overview)
2. [Why NeRF?](#why-nerf)
3. [Supported Methods](#supported-methods)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Data Flow](#data-flow)
7. [Training](#training)
8. [Rendering](#rendering)
9. [OpenNeRF Semantic Features](#opennerf-semantic-features)
10. [Exporting Geometry](#exporting-geometry)
11. [GSplat vs NeRF Comparison](#gsplat-vs-nerf-comparison)
12. [Configuration Reference](#configuration-reference)
13. [Troubleshooting](#troubleshooting)

---

## Overview

The `src/nerf/` module adds **nerfstudio-based Neural Radiance Fields** as a
drop-in alternative to the existing Gaussian Splatting backend. Both methods
share the same upstream pipeline (DICOM → Preprocess → Segment → Mesh) and
the same view-generation stage. They diverge at training time:

```
                     ┌────────────────────────┐
  Mesh + Views ─────►│  GaussianSplattingTrainer  │──► PLY model ──► GaussianRenderer
                     └────────────────────────┘
                     ┌────────────────────────┐
  Mesh + Views ─────►│  NerfDatasetAdapter       │──► nerfstudio dataset
                     │  OpenNerfTrainer           │──► checkpoint   ──► NerfRenderer
                     └────────────────────────┘
```

### Module Files

| File | Class | Purpose |
|------|-------|---------|
| `nerfstudio_adapter.py` | `NerfDatasetAdapter` | Converts pipeline cameras/images into nerfstudio `transforms.json` |
| `opennerf_trainer.py` | `OpenNerfTrainer` | Trains Nerfacto or OpenNeRF (API + CLI modes) |
| `opennerf_trainer.py` | `NerfTrainingConfig` | Dataclass mirroring `TrainingConfig` for NeRF |
| `nerf_renderer.py` | `NerfRenderer` | Renders trained models; same interface as `GaussianRenderer` |

---

## Why NeRF?

| Advantage | Explanation |
|-----------|-------------|
| **View synthesis quality** | NeRF excels at smooth, artifact-free novel views from limited training images |
| **Volumetric representation** | Naturally models semi-transparent structures (cartilage, soft tissue) |
| **Semantic features (OpenNeRF)** | Learns a 3D CLIP feature field — enables text queries like "show the fracture" |
| **Geometry export** | `ns-export` extracts dense point clouds and meshes from the learned density field |
| **Active ecosystem** | nerfstudio provides optimized implementations, schedulers, and a web viewer |

---

## Supported Methods

### Nerfacto (default)

nerfstudio's production-ready NeRF combining the best techniques:

- **Instant-NGP hash encoding** for fast training
- **Proposal-network sampling** (two-stage importance sampling)
- **Per-image appearance embeddings** (handles lighting variation)
- Distortion and interlevel losses for clean geometry

Best for: **Geometry + appearance** when you don't need semantic queries.

### OpenNeRF

Extends Nerfacto with an additional **3D feature field**:

- Distills **CLIP** (or DINO) features from 2D images into 3D space
- Enables **open-vocabulary querying**: render relevancy maps for any text prompt
- Feature vectors are stored alongside density/color at every 3D point

Best for: **Semantic understanding** — e.g., highlighting "fracture line",
"C5 vertebra", or "spinous process" in the 3D model.

**Reference:** Engelmann et al., *"OpenNeRF: Open Set 3D Neural Scene Segmentation
with Pixel-Wise Features and Rendered Novel Views"*, 2024.
[docs.nerf.studio/nerfology/methods/opennerf.html](https://docs.nerf.studio/nerfology/methods/opennerf.html)

---

## Installation

### Prerequisites

- Python 3.10+
- CUDA 11.8+ and PyTorch 2.x
- 8 GB+ VRAM (16 GB recommended for OpenNeRF)

### Install nerfstudio

```bash
# Activate the pipeline environment
conda activate gsplat-spine

# Install nerfstudio (includes Nerfacto)
pip install nerfstudio>=1.1.0

# Verify
ns-train --help
ns-render --help

# (Optional) Install OpenNeRF
pip install git+https://github.com/opennerf/opennerf.git

# (Optional) Install CLIP for text queries
pip install git+https://github.com/openai/CLIP.git
```

### Verify GPU

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Quick Start

### Standalone Script

```bash
# Train Nerfacto from a mesh
python scripts/06b_train_nerf.py \
    --mesh meshes/cervical_spine.ply \
    --output output/nerf/ \
    --method nerfacto \
    --num-iterations 30000

# Train OpenNeRF
python scripts/06b_train_nerf.py \
    --mesh meshes/ \
    --output output/nerf/ \
    --method opennerf \
    --export-pointcloud \
    --export-mesh
```

### Full Pipeline

```bash
# Use NeRF instead of GSplat
python scripts/run_pipeline.py \
    --input /path/to/dicom \
    --output /path/to/output \
    --method nerf \
    --nerf-method nerfacto

# Run both methods side by side
python scripts/run_pipeline.py \
    --input /path/to/dicom \
    --output /path/to/output \
    --method both
```

### Python API

```python
from src.nerf import NerfDatasetAdapter, OpenNerfTrainer, NerfTrainingConfig, NerfRenderer
from src.gaussian_splatting import ViewGenerator

# 1. Generate views (shared with GSplat)
generator = ViewGenerator(num_views=100)
cameras = generator.generate_cameras_orbit(center, radius)
images = generator.render_views(mesh, cameras, output_dir="views/images")

# 2. Convert to nerfstudio format
adapter = NerfDatasetAdapter("dataset/")
transforms = adapter.from_pipeline_cameras(cameras, images)
adapter.add_train_val_split(val_ratio=0.1)

# 3. Train
config = NerfTrainingConfig(method="nerfacto", max_num_iterations=30000)
trainer = OpenNerfTrainer(config, output_dir="output/nerf")
trainer.setup_from_transforms(transforms)
results = trainer.train()

# 4. Render
renderer = NerfRenderer()
renderer.load_model("output/nerf")
image = renderer.render(cameras[0])
```

---

## Data Flow

### Dataset Conversion

The pipeline's `ViewGenerator` outputs:
- **images**: `view_XXXX.png` rendered from PyVista
- **transforms.json**: GSplat-format with `camera_angle_x` + per-frame `transform_matrix`

nerfstudio expects a different format with **per-frame intrinsics** (`fl_x`, `fl_y`, `cx`, `cy`).
`NerfDatasetAdapter` handles this conversion:

```
Pipeline cameras ──► NerfDatasetAdapter.from_pipeline_cameras()
                          │
                          ├── images/frame_00000.png
                          ├── images/frame_00001.png
                          ├── ...
                          ├── transforms.json           (nerfstudio format)
                          ├── transforms_train.json     (90% split)
                          └── transforms_val.json       (10% split)
```

### nerfstudio transforms.json Format

```json
{
  "camera_model": "OPENCV",
  "orientation_override": "none",
  "frames": [
    {
      "file_path": "images/frame_00000.png",
      "transform_matrix": [              // 4×4 camera-to-world
        [r00, r01, r02, tx],
        [r10, r11, r12, ty],
        [r20, r21, r22, tz],
        [0,   0,   0,   1]
      ],
      "fl_x": 692.82,                   // focal length x (pixels)
      "fl_y": 692.82,                   // focal length y (pixels)
      "cx": 400.0,                      // principal point x
      "cy": 400.0,                      // principal point y
      "w": 800,
      "h": 800
    }
  ]
}
```

---

## Training

### Training Modes

The `OpenNerfTrainer` supports two execution modes:

#### 1. API Mode (in-process)

Constructs nerfstudio config objects, builds the pipeline, and trains entirely
within the current Python process. Provides the richest control.

```python
trainer = OpenNerfTrainer(config, output_dir="output/")
trainer.setup_from_transforms("dataset/transforms.json")
results = trainer.train()  # Tries API first
```

#### 2. CLI Mode (subprocess fallback)

If nerfstudio isn't importable (e.g., separate environment), falls back to
calling `ns-train` as a subprocess:

```bash
ns-train nerfacto \
    --data dataset/ \
    --output-dir output/ \
    --max-num-iterations 30000 \
    --vis tensorboard \
    nerfstudio-data \
    --downscale-factor 1
```

Progress is parsed from stdout and logged.

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `method` | `nerfacto` | `nerfacto` or `opennerf` |
| `max_num_iterations` | 30000 | Total training steps |
| `num_nerf_samples_per_ray` | 48 | Samples along each ray |
| `hidden_dim` | 64 | MLP hidden dimension |
| `max_res` | 2048 | Hash grid maximum resolution |
| `log2_hashmap_size` | 19 | Hash table size (2^19 entries) |
| `lr_init` | 0.01 | Initial learning rate |
| `lr_final` | 0.0001 | Final learning rate (cosine decay) |
| `distortion_loss_mult` | 0.002 | Weight for distortion loss |
| `mixed_precision` | `true` | FP16 training for speed |

See `configs/nerf_training.yaml` for the full reference.

---

## Rendering

`NerfRenderer` provides the same interface as `GaussianRenderer`:

```python
from src.nerf import NerfRenderer

renderer = NerfRenderer(device="cuda")
renderer.load_model("output/nerf/")

# Single view
image = renderer.render(camera_params)  # (H, W, 3) uint8

# Orbit video
renderer.render_orbit_video(
    output_path="orbit.mp4",
    center=mesh.centroid,
    radius=150.0,
    num_frames=120,
    fps=30,
)
```

### Rendering Modes

| Mode | Mechanism | Speed |
|------|-----------|-------|
| API | `pipeline.model.get_outputs()` | Fast (in-process) |
| CLI | `ns-render camera-path` subprocess | Slower (process spawn) |

---

## OpenNeRF Semantic Features

OpenNeRF learns a **CLIP feature field** alongside the radiance field. This
enables 3D open-vocabulary querying — you can query any anatomy by text:

### Feature Map Rendering

```python
result = renderer.render(camera, render_features=True)
# result["rgb"]      – (H, W, 3) uint8
# result["features"] – (H, W, 512) float32 CLIP features
```

### Text-Based Relevancy Map

```python
relevancy = renderer.query_text("fracture line", camera)
# relevancy – (H, W) float32, per-pixel CLIP similarity

import matplotlib.pyplot as plt
plt.imshow(relevancy, cmap="hot")
plt.title("Relevancy: 'fracture line'")
plt.savefig("fracture_heatmap.png")
```

### 3D Feature Querying

```python
import numpy as np

points = np.array([[10.5, 20.3, 15.1], ...])  # world-space (N, 3)
features = renderer.query_features(points)      # (N, 512)
```

### Medical Query Examples

| Query | Expected Highlight |
|-------|--------------------|
| `"cervical vertebra body"` | Vertebral body cortex |
| `"spinous process"` | Posterior bony projections |
| `"fracture line"` | Fracture-related discontinuities |
| `"C5 vertebra"` | Fifth cervical vertebra region |
| `"intervertebral disc"` | Disc spaces between vertebrae |

---

## Exporting Geometry

After training, extract explicit geometry from the NeRF:

### Point Cloud

```python
trainer.export_pointcloud(
    output_path="exports/pointcloud.ply",
    num_points=1_000_000,
)
```

Or via CLI:

```bash
ns-export pointcloud \
    --load-config output/nerf/config.yml \
    --output-dir exports/ \
    --num-points 1000000 \
    --remove-outliers True
```

### Mesh (Marching Cubes on Density Field)

```python
trainer.export_mesh(
    output_path="exports/nerf_mesh.ply",
    resolution=256,
)
```

The exported PLY files are compatible with the rest of the pipeline
(VLM chatbot, visualization module, etc.).

---

## GSplat vs NeRF Comparison

### Performance

| Metric | Gaussian Splatting | Nerfacto | OpenNeRF |
|--------|-------------------|----------|----------|
| Training time (30K steps) | ~20 min | ~40 min | ~60 min |
| VRAM usage | 4–8 GB | 6–12 GB | 10–16 GB |
| Render speed (800×800) | **~3 ms** | ~200 ms | ~300 ms |
| PSNR (typical) | 28–32 dB | 30–34 dB | 29–33 dB |
| SSIM (typical) | 0.92–0.96 | 0.94–0.97 | 0.93–0.96 |

### Feature Comparison

| Capability | GSplat | Nerfacto | OpenNeRF |
|------------|--------|----------|----------|
| Real-time rendering | ✅ | ❌ | ❌ |
| Explicit geometry | ✅ (point cloud) | Via export | Via export |
| View-dependent effects | ✅ (SH) | ✅ (MLP) | ✅ (MLP) |
| Semantic querying | ❌ | ❌ | ✅ (CLIP) |
| Density field access | ❌ | ✅ | ✅ |
| Web viewer | ❌ | ✅ (nerfstudio) | ✅ (nerfstudio) |
| Mesh export | Manual | ✅ `ns-export` | ✅ `ns-export` |

### When to Use What

- **Gaussian Splatting**: Real-time rendering, quick turnaround, explicit geometry
- **Nerfacto**: Best image quality, density field for mesh extraction
- **OpenNeRF**: Need semantic search, text-based 3D annotation, research

---

## Configuration Reference

All NeRF parameters are in `configs/nerf_training.yaml`. Key sections:

```yaml
method: nerfacto          # or "opennerf"

model:
  num_nerf_samples_per_ray: 48
  max_res: 2048
  log2_hashmap_size: 19
  hidden_dim: 64

opennerf:
  feature_source: clip
  feature_dim: 512
  feature_loss_weight: 0.01

training:
  max_num_iterations: 30000
  learning_rate:
    init: 0.01
    final: 0.0001

loss:
  interlevel_loss_mult: 1.0
  distortion_loss_mult: 0.002
  depth_loss_mult: 0.001

medical:
  fracture_aware:
    enabled: true
    fracture_view_upsample: 3
```

See [CONFIGURATION.md](CONFIGURATION.md) for the complete config reference.

---

## Troubleshooting

### nerfstudio not found

```
ModuleNotFoundError: No module named 'nerfstudio'
```

**Fix:** Install nerfstudio in your conda environment:
```bash
pip install nerfstudio>=1.1.0
```

### ns-train exits with non-zero code

Check the log at `output/nerf/ns_train.log`. Common causes:
- Wrong CUDA version (`torch.cuda.is_available()` returns `False`)
- Malformed `transforms.json` (use `NerfDatasetAdapter` to generate it)
- Out of VRAM — reduce `max_res` or `hidden_dim`

### OpenNeRF method not registered

```
Method 'opennerf' not in nerfstudio registry
```

**Fix:** Install OpenNeRF separately:
```bash
pip install git+https://github.com/opennerf/opennerf.git
ns-train opennerf --help  # should now work
```

### CLIP import error

```
ModuleNotFoundError: No module named 'clip'
```

**Fix:**
```bash
pip install git+https://github.com/openai/CLIP.git
```

### Slow rendering

- API mode is ~5× faster than CLI mode. Ensure nerfstudio is importable.
- Use `mixed_precision: true` in config.
- Reduce render resolution for preview (e.g., `--downscale-factor 2`).

### Empty renders

- Verify the transforms.json has valid camera-to-world matrices
- Check that scene bounds are reasonable (`adapter.get_scene_bounds()`)
- Try increasing `num_nerf_samples_per_ray` to 64 or 96
