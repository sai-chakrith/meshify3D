# meshify3D

> End-to-end cervical spine CT scan processing pipeline — from DICOM to interactive 3D reconstruction.

Meshify3D processes **RSNA 2022 Cervical Spine CT** scans through a multi-stage pipeline producing 3D reconstructions with fracture detection, powered by **Gaussian Splatting**, **NeRF** (nerfstudio), and a **Gemini Vision** chatbot for interactive medical analysis.

---

## Key Capabilities

- **DICOM → NIfTI** conversion with metadata preservation
- **Bone HU windowing** (W=1800, L=400) and 1 mm isotropic resampling
- **TotalSegmentator** vertebrae segmentation (C1–C7)
- **Fracture detection** via RSNA annotations or intensity analysis
- **Marching Cubes** mesh extraction with Taubin smoothing
- **3D Gaussian Splatting** (gsplat) for real-time rendering
- **NeRF** (Nerfacto / OpenNeRF via nerfstudio) for volumetric + semantic rendering
- **Gemini Vision VLM** chatbot for interactive scan analysis
- **Azure Functions** REST API for cloud deployment
- **Docker** local development environment with GPU support

---

## Project Structure

```
meshify3D/
├── function_app.py             # Azure Functions REST API (8 endpoints)
├── host.json                   # Azure Functions host config
├── requirements.txt            # Root Python dependencies
├── static/
│   └── index.html              # Web UI
│
├── Scripts/
│   ├── GaussianSplatting/      # Core pipeline engine
│   │   ├── configs/            #   YAML configs for every stage
│   │   ├── src/                #   Library modules
│   │   │   ├── preprocessing/  #     DICOM, HU windowing, resampling
│   │   │   ├── segmentation/   #     TotalSegmentator wrapper
│   │   │   ├── fracture_detection/ # Annotation + intensity detection
│   │   │   ├── mesh_generation/#     Marching Cubes, mesh processing
│   │   │   ├── point_cloud/    #     Point sampling, Gaussian init
│   │   │   ├── gaussian_splatting/ # View gen, GSplat training
│   │   │   ├── nerf/           #     Nerfacto / OpenNeRF backend
│   │   │   └── visualization/  #     Volume, mesh, splat viewers
│   │   ├── scripts/            #   Pipeline scripts (01–07 + run_pipeline.py)
│   │   └── docs/               #   Technical documentation
│   │
│   └── LLM/
│       └── medical_llm/        # RAG chatbot + Gemini Vision VLM
│           ├── llm/            #   LLM providers (Gemini, Ollama)
│           ├── rag/            #   Retriever, mesh renderer, pipeline context
│           └── config/         #   Environment settings
│
├── nerf/                       # Standalone GPU NeRF module (RTX 4060 8GB)
│   ├── train.py                #   nerfstudio training wrapper
│   ├── render.py               #   Camera path + rendering
│   ├── export.py               #   Mesh / point cloud / splat export
│   ├── serve.py                #   HTTP inference server (:8765)
│   ├── configs/                #   RTX 4060-optimised YAML configs
│   └── utils/                  #   GPU monitor, data converter
│
├── local/                      # Docker local development environment
│   ├── docker-compose.yml      #   3-service stack (functions, nerf, azurite)
│   ├── Dockerfile.functions    #   CPU Azure Functions container
│   ├── Dockerfile.nerf         #   CUDA 12.1 GPU NeRF container
│   ├── Makefile                #   `make up`, `make train`, etc.
│   └── scripts/                #   setup.sh, test.sh, train_nerf.sh
│
└── Output_AWS_Client_H100/     # Reference: H100 training outputs & model docs
```

---

## Quick Start

### 1. Azure Functions (REST API)

```bash
# Install dependencies
pip install -r requirements.txt

# Start locally
func start
# → http://localhost:7071/api/
```

### 2. Full Pipeline (Gaussian Splatting + NeRF)

```bash
cd Scripts/GaussianSplatting
conda env create -f environment.yml
conda activate gsplat-spine
pip install -e .

# Run full pipeline
python scripts/run_pipeline.py \
    --input /path/to/dicom \
    --output /path/to/output \
    --method both \
    --device cuda
```

### 3. Docker Local Environment

```bash
cd local
make setup
make up
# → Functions at :7071, NeRF at :8765, Azurite at :10000
```

---

## REST API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/api/` | Web UI homepage |
| POST | `/api/upload` | Upload DICOM / mesh file |
| POST | `/api/generate-mesh` | Generate mesh from volume |
| POST | `/api/meshify` | Run full pipeline |
| GET | `/api/health` | Health check |
| GET | `/api/info` | Version + capabilities |
| POST | `/api/chat` | VLM chat (text + pipeline context) |
| POST | `/api/chat/render` | VLM chat with mesh renders |

---

## Pipeline Overview

```
DICOM ─► NIfTI ─► Preprocessed ─► Segmented (C1-C7) ─► Mesh ─┬─► Gaussian Splatting
                                                               └─► NeRF (Nerfacto / OpenNeRF)
                                                                         │
                                          Fracture Detection ◄───────────┘
                                                │
                                          Visualisation + VLM Chat
```

---

## Documentation

| Document | Location | Description |
|----------|----------|-------------|
| [Pipeline](Scripts/GaussianSplatting/docs/PIPELINE.md) | GaussianSplatting/docs/ | Stage-by-stage walkthrough |
| [API Reference](Scripts/GaussianSplatting/docs/API_REFERENCE.md) | GaussianSplatting/docs/ | Class & function signatures |
| [Architecture](Scripts/GaussianSplatting/docs/ARCHITECTURE.md) | GaussianSplatting/docs/ | System design & data flow |
| [NeRF Integration](Scripts/GaussianSplatting/docs/NERF_INTEGRATION.md) | GaussianSplatting/docs/ | NeRF backend guide |
| [Configuration](Scripts/GaussianSplatting/docs/CONFIGURATION.md) | GaussianSplatting/docs/ | All YAML config options |
| [Deployment](Scripts/GaussianSplatting/docs/DEPLOYMENT.md) | GaussianSplatting/docs/ | Azure, Docker, GPU cluster |
| [Contributing](Scripts/GaussianSplatting/docs/CONTRIBUTING.md) | GaussianSplatting/docs/ | Code style & PR process |
| [Local Docker](local/README.md) | local/ | Docker dev environment |
| [H100 Model Docs](Output_AWS_Client_H100/server/output/docs/README.md) | Output_AWS/ | ML model reference docs |

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Medical I/O** | pydicom, nibabel, dicom2nifti, SimpleITK |
| **Segmentation** | TotalSegmentator, MONAI, PyTorch |
| **Mesh** | scikit-image, trimesh, open3d, pyvista |
| **Gaussian Splatting** | gsplat, PyTorch |
| **NeRF** | nerfstudio (Nerfacto, OpenNeRF), PyTorch |
| **VLM / LLM** | google-generativeai (Gemini 1.5 Pro), Ollama |
| **RAG** | thefuzz (fuzzy matching) |
| **Cloud** | Azure Functions v2 (Python), Azurite |
| **Containers** | Docker, NVIDIA Container Toolkit |

---

## Requirements

- Python 3.10+
- CUDA 11.8+ (GPU training)
- 16 GB+ RAM, 8 GB+ VRAM recommended
- Azure Functions Core Tools v4 (for local API)

---

## License

MIT License — see LICENSE for details.
