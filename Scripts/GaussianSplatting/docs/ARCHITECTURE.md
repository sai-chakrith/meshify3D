# System Architecture

> Module map, data flow, and design decisions for the meshify3D pipeline.

---

## High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                           meshify3D                                  │
├────────────────┬────────────────────────────┬────────────────────────┤
│  Azure Funcs   │   GaussianSplatting Core    │   Medical LLM         │
│  (REST API)    │   (Pipeline Engine)         │   (RAG + VLM)         │
├────────────────┴────────────────────────────┴────────────────────────┤
│                      Shared Libraries                                │
│  numpy · scipy · torch · nibabel · trimesh · nerfstudio              │
└──────────────────────────────────────────────────────────────────────┘
```

### Three Subsystems

| Subsystem | Location | Purpose |
|-----------|----------|---------|
| **Pipeline Engine** | `Scripts/GaussianSplatting/` | CT → 3D processing (preprocessing, segmentation, mesh, GSplat, NeRF) |
| **Medical LLM** | `Scripts/LLM/medical_llm/` | RAG chatbot + Gemini Vision for interactive analysis |
| **Azure Functions** | Root (`function_app.py`) | REST API layer exposing endpoints for upload, generate, chat |

---

## Pipeline Engine

### Module Dependency Graph

```
preprocessing/
├── dicom_loader.py          ── (pydicom, nibabel)
├── dicom_to_nifti.py        ── (dicom2nifti)
├── hu_windowing.py          ── (numpy)
├── intensity_normalization.py ── (numpy, scipy)
├── resampling.py            ── (SimpleITK)
└── roi_cropping.py          ── (numpy)

segmentation/
├── vertebrae_segmentor.py   ── (TotalSegmentator, nibabel)
└── postprocessing.py        ── (scipy.ndimage, cc3d)

fracture_detection/
├── fracture_detector.py     ── (pandas, numpy)
└── fracture_localizer.py    ── (scipy, numpy)

mesh_generation/
├── marching_cubes.py        ── (scikit-image, trimesh)
├── mesh_processing.py       ── (trimesh, open3d)
└── mesh_utils.py            ── (numpy)

point_cloud/
├── point_cloud_generator.py ── (trimesh, numpy)
├── feature_extraction.py    ── (numpy, scipy)
└── gaussian_init.py         ── (numpy)

gaussian_splatting/
├── view_generator.py        ── (pyvista, numpy)
├── gsplat_trainer.py        ── (torch, gsplat)
└── renderer.py              ── (torch, gsplat, plyfile)

nerf/                         ← NEW
├── nerfstudio_adapter.py    ── (numpy, imageio)
├── opennerf_trainer.py      ── (nerfstudio, subprocess)
└── nerf_renderer.py         ── (nerfstudio, torch, clip)

visualization/
├── volume_viewer.py         ── (matplotlib, pyvista)
├── mesh_viewer.py           ── (pyvista, vedo)
├── splat_viewer.py          ── (pyvista, matplotlib)
└── interactive_viewer.py    ── (pyvista)
```

### Data Flow Through Pipeline

```
     ┌──────────┐
     │  DICOM   │  Raw CT series
     └────┬─────┘
          │  DICOMLoader / DICOMToNIfTIConverter
          ▼
     ┌──────────┐
     │  NIfTI   │  .nii.gz volume + affine matrix
     └────┬─────┘
          │  HUWindowing → VolumeResampler → IntensityNormalizer
          ▼
     ┌──────────┐
     │Processed │  Bone-windowed, 1mm isotropic, [0,1] normalised
     └────┬─────┘
          │  VertebraeSegmentor (TotalSegmentator)
          ▼
     ┌──────────┐
     │  Masks   │  Per-vertebra binary masks (C1-C7)
     └────┬─────┘
          │  MarchingCubesExtractor → MeshProcessor
          ▼
     ┌──────────┐
     │  Meshes  │  PLY files — smoothed, decimated
     └────┬─────┘
          │           ┌────────────────────────────────────────┐
          ├──────────►│  FractureDetector / FractureLocalizer  │
          │           └───────────────┬────────────────────────┘
          │                           │ fracture_results.json
          ▼                           ▼
     ┌──────────────────────────────────────┐
     │      ViewGenerator (shared)          │
     │  100 orbital cameras + rendered PNGs │
     └──────────┬───────────────┬───────────┘
                │               │
                ▼               ▼
     ┌──────────────┐  ┌──────────────┐
     │  Gaussian    │  │  Nerfacto /  │
     │  Splatting   │  │  OpenNeRF    │
     │  Trainer     │  │  Trainer     │
     └──────┬───────┘  └──────┬───────┘
            │                 │
            ▼                 ▼
     ┌──────────────┐  ┌──────────────┐
     │  PLY model   │  │  Checkpoint  │
     │  (explicit)  │  │  (volumetric)│
     └──────┬───────┘  └──────┬───────┘
            │                 │
            └────────┬────────┘
                     ▼
     ┌──────────────────────────┐
     │   Visualization / VLM    │
     │   InteractiveViewer      │
     │   GeminiVisionProvider   │
     └──────────────────────────┘
```

### Key Data Types Flowing Between Stages

| Between | Data Type | Format |
|---------|-----------|--------|
| DICOM → NIfTI | Volume + metadata | `.nii.gz`, dict |
| NIfTI → Preprocess | Volume + affine | ndarray (D, H, W), 4×4 |
| Preprocess → Segment | Normalised volume | ndarray float32 [0, 1] |
| Segment → Mesh | Binary masks | dict of ndarray bool |
| Mesh → GSplat | Mesh + cameras + images | MeshData, CameraParameters, ndarray |
| Mesh → NeRF | transforms.json + images | JSON, PNGs |
| GSplat → Viz | Trained model | `.ply` (positions + SH + opacities) |
| NeRF → Viz | Trained model | nerfstudio checkpoint (`config.yml` + `.ckpt`) |

---

## Medical LLM Subsystem

```
Scripts/LLM/medical_llm/
├── app.py                    # CLI interface with /load, /mesh, /scan commands
├── config/
│   └── settings.py           # Environment-based configuration
├── llm/
│   ├── base.py               # Abstract LLMProvider interface
│   ├── gemini.py             # Gemini text provider
│   ├── gemini_vision.py      # Gemini Vision multimodal provider
│   └── ollama.py             # Ollama local LLM provider
├── rag/
│   ├── retriever.py          # FuzzyWuzzy Q&A retrieval
│   ├── pipeline_context.py   # Loads pipeline output as LLM context
│   └── mesh_renderer.py      # Renders 3D meshes as 2D PNGs for VLM
└── data/
    └── qa_pairs.json         # Knowledge base
```

### VLM Analysis Flow

```
User question ─► PipelineContextLoader ─► structured context (fracture JSON, mesh stats)
                                      │
                     MeshSnapshotRenderer ─► multi-view PNGs (2D projections)
                                      │
                     GeminiVisionProvider ─► ask_with_base64_images()
                                      │
                              ◄───────┘  LLM response with medical analysis
```

---

## Azure Functions Layer

```
function_app.py
├── GET  /                  ── serve_homepage()     → static/index.html
├── POST /api/upload        ── upload_image()       → receive DICOM/mesh
├── POST /api/generate      ── generate_mesh()      → trigger pipeline
├── GET  /api/meshify       ── meshify_main()       → pipeline status
├── GET  /api/health        ── health_check()       → {"status": "healthy"}
├── GET  /api/info          ── get_info()           → version, capabilities
├── POST /api/chat          ── chat_endpoint()      → text chat via VLM
└── POST /api/chat/render   ── chat_render_endpoint() → chat + mesh renders
```

---

## Standalone NeRF Module

A self-contained GPU module at the project root for local NeRF training/serving on consumer GPUs (RTX 4060 8GB):

```
nerf/
├── __init__.py              # Module metadata & GPU target
├── __main__.py              # CLI entry: python -m nerf <command>
├── train.py                 # ns-train subprocess wrapper
├── render.py                # Camera path generation + ns-render
├── export.py                # Mesh / point cloud / splat export
├── serve.py                 # HTTP inference server (:8765)
├── configs/
│   ├── rtx4060_nerfacto.yaml  # Nerfacto optimised for 8GB VRAM
│   └── rtx4060_opennerf.yaml  # OpenNeRF optimised for 8GB VRAM
└── utils/
    ├── data_converter.py    # Mesh → nerfstudio dataset
    └── gpu_monitor.py       # VRAM monitoring + OOM prevention
```

---

## Docker Local Environment

```
local/
├── docker-compose.yml       # 3-service stack
├── Dockerfile.functions     # Azure Functions (CPU)
├── Dockerfile.nerf          # CUDA 12.1 + nerfstudio (GPU)
├── Makefile                 # make up / train / test shortcuts
└── scripts/
    ├── setup.sh             # First-time setup
    ├── test.sh              # Integration tests
    └── train_nerf.sh        # NeRF training wrapper
```

Services: **functions** (:7071), **azurite** (:10000-10002), **nerf** (:8765 GPU).
Volumes: `shared-data` for meshes/models, `nerf-cache` for torch hub.

---

## Design Decisions

### 1. Two 3D Backends

**Decision:** Support both Gaussian Splatting and NeRF, share view generation.

**Rationale:** GSplat gives real-time rendering; NeRF (especially OpenNeRF) provides
semantic features and superior novel-view quality. Medical researchers need both —
fast preview (GSplat) and deep analysis (OpenNeRF).

### 2. Dual Training Modes (API + CLI)

**Decision:** `OpenNerfTrainer` tries nerfstudio Python API first, falls back to `ns-train` subprocess.

**Rationale:** API mode is faster and gives richer return values. CLI mode works
when nerfstudio is in a different conda environment or not importable (e.g.,
Azure Functions where only rendering is needed).

### 3. Shared Camera Model

**Decision:** `CameraParameters` from `view_generator.py` is the universal camera type.

**Rationale:** One camera representation flows through the entire pipeline:
view generation → GSplat training → GSplat rendering → NeRF data conversion →
NeRF rendering. `NerfDatasetAdapter` handles the nerfstudio format conversion.

### 4. Pipeline-as-Scripts

**Decision:** Numbered scripts (`01_convert_dicom.py` … `07_visualize_results.py`)
plus `run_pipeline.py` orchestrator.

**Rationale:** Each stage can be run independently for debugging. The orchestrator
chains them with `--skip-steps` / `--only-steps` for partial runs.

### 5. VLM for Medical Analysis

**Decision:** Gemini Vision with mesh snapshots and pipeline context injection.

**Rationale:** VLMs can't read 3D files directly. `MeshSnapshotRenderer` converts
meshes to multi-view 2D PNGs, and `PipelineContextLoader` injects fracture/
segmentation results as structured text. This gives the VLM everything it needs.

### 6. Standalone GPU Module

**Decision:** Separate `nerf/` module at project root, optimised for RTX 4060 8GB.

**Rationale:** The pipeline engine's `src/nerf/` targets cloud/cluster GPUs with
ample VRAM. Consumer GPUs need tighter memory configs, VRAM monitoring, and OOM
prevention. The standalone module wraps nerfstudio CLI commands and adds a serving
layer for the Docker environment.

### 7. Docker Local Development

**Decision:** 3-service Docker Compose in `local/` with GPU passthrough.

**Rationale:** Developers need to test the full stack locally — Azure Functions
(CPU), storage emulation (Azurite), and GPU NeRF — without deploying to the cloud.
Docker ensures reproducible environments and isolates CUDA dependencies.

---

## Dependency Architecture

### External Libraries by Layer

| Layer | Critical Dependencies |
|-------|----------------------|
| Medical I/O | pydicom, nibabel, dicom2nifti, SimpleITK |
| Segmentation | TotalSegmentator, monai, torch |
| Mesh | scikit-image, trimesh, open3d, pyvista |
| Gaussian Splatting | gsplat, torch, plyfile |
| NeRF | nerfstudio, torch |
| VLM | google-generativeai, Pillow |
| RAG | thefuzz, python-Levenshtein |
| Visualisation | matplotlib, plotly, vedo, imageio |
| Cloud | azure-functions |
| Containers | Docker, NVIDIA Container Toolkit |

### Python Version

- **Minimum:** 3.9 (typing features)
- **Recommended:** 3.10 (conda environment default)
- **Tested:** 3.10, 3.11

### CUDA Requirements

| Component | CUDA Version | VRAM |
|-----------|-------------|------|
| TotalSegmentator | 11.8+ | 6 GB |
| GSplat training | 11.8+ | 8 GB |
| Nerfacto training | 11.8+ | 10 GB |
| OpenNeRF training | 11.8+ | 16 GB |
