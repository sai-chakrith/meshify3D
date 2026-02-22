# Meshify3D Documentation

> Cervical Spine CT → 3D Gaussian Splatting / OpenNeRF Pipeline

## Documentation Index

| Document | Description |
|----------|-------------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture, module map, data flow diagrams |
| [PIPELINE.md](PIPELINE.md) | Detailed per-stage pipeline walkthrough (existing) |
| [NERF_INTEGRATION.md](NERF_INTEGRATION.md) | OpenNeRF / Nerfacto backend — setup, usage, and comparison with GSplat |
| [API_REFERENCE.md](API_REFERENCE.md) | Full class and function reference for every module |
| [CONFIGURATION.md](CONFIGURATION.md) | Config YAML reference for all stages |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Azure Functions deployment, Docker, cloud scaling |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Code style, branch strategy, PR process |

---

## Quick Links

### Getting Started

```bash
# 1. Create environment
conda env create -f environment.yml
conda activate gsplat-spine
pip install -e .

# 2. Run full pipeline (Gaussian Splatting)
python scripts/run_pipeline.py \
    --input /path/to/dicom \
    --output /path/to/output \
    --method gsplat

# 3. Run full pipeline (NeRF)
python scripts/run_pipeline.py \
    --input /path/to/dicom \
    --output /path/to/output \
    --method nerf --nerf-method nerfacto
```

### Choose Your 3D Backend

| Feature | Gaussian Splatting | Nerfacto | OpenNeRF |
|---------|-------------------|----------|----------|
| Training speed | ★★★★★ | ★★★☆☆ | ★★☆☆☆ |
| Render quality | ★★★★☆ | ★★★★★ | ★★★★★ |
| Real-time render | ✅ (rasterisation) | ❌ (ray marching) | ❌ |
| Semantic queries | ❌ | ❌ | ✅ (CLIP features) |
| Memory usage | Low | Medium | High |
| Point cloud export | N/A (already explicit) | ✅ `ns-export` | ✅ `ns-export` |

See [NERF_INTEGRATION.md](NERF_INTEGRATION.md) for the full comparison.

---

## Project Overview

Meshify3D processes **RSNA 2022 Cervical Spine CT** scans through a 7-stage pipeline, producing interactive 3D visualisations with fracture detection:

```
DICOM ─► NIfTI ─► Preprocessed ─► Segmented (C1-C7) ─► Mesh ─┬─► Gaussian Splatting
                                                               └─► OpenNeRF / Nerfacto
                                                                         │
                                          Fracture Detection ◄───────────┘
                                                │
                                          Visualisation + VLM Chat
```

### Key Capabilities

- **DICOM → NIfTI** conversion with metadata preservation
- **Bone HU windowing** (W=1800, L=400) and 1 mm isotropic resampling
- **TotalSegmentator** vertebrae segmentation (C1–C7)
- **Fracture detection** via RSNA annotations or intensity analysis
- **Marching Cubes** mesh extraction with Taubin smoothing
- **3D Gaussian Splatting** (gsplat) for real-time rendering
- **OpenNeRF / Nerfacto** (nerfstudio) for volumetric + semantic rendering
- **Gemini Vision VLM** chatbot for interactive medical analysis
- **Azure Functions** deployment for cloud-based inference
- **Standalone NeRF module** (`nerf/`) optimised for RTX 4060 8GB
- **Docker local environment** (`local/`) with 3-service Compose stack
