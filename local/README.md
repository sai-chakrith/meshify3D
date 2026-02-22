# meshify3D — Local Development Environment

Docker-based local testing for the full meshify3D stack, including GPU NeRF training on your RTX 4060.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  docker compose (local/)                                    │
│                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  functions    │  │  azurite     │  │  nerf (GPU)      │  │
│  │  :7071 → :80 │  │  :10000-02   │  │  :8765           │  │
│  │              │  │              │  │                  │  │
│  │  Azure Funcs  │  │  Storage     │  │  Train + Serve   │  │
│  │  REST API     │──│  Emulator    │  │  RTX 4060 8GB    │  │
│  │  VLM Chat     │  │              │  │  nerfstudio      │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
│          │                                     │            │
│          └──────── meshify-net (bridge) ───────┘            │
│                                                             │
│  Volumes:                                                   │
│    shared-data → /data    (meshes, models, outputs)         │
│    nerf-cache  → ~/.cache (torch hub, nerfstudio)           │
│    azurite-data           (blob/queue/table storage)        │
└─────────────────────────────────────────────────────────────┘
```

## Prerequisites

| Tool | Version | Required For |
|------|---------|-------------|
| Docker Desktop | 4.x+ | All services |
| NVIDIA Driver | 535+ | NeRF container |
| NVIDIA Container Toolkit | 1.14+ | NeRF container |
| make | any | `Makefile` shortcuts |

> **No GPU?** You can still run `make up-functions` — it starts only the Azure Functions + Azurite containers (CPU only).

## Quick Start

```bash
# 1. Go to local/
cd local

# 2. First-time setup
make setup

# 3. Edit .env with your API keys
#    At minimum set GEMINI_API_KEY for chat to work
nano .env

# 4. Start everything
make up

# 5. Open the app
open http://localhost:7071/api/

# 6. Run tests
make test
```

## Commands (Makefile)

```bash
make help            # Show all commands

# ─── Services ───
make up              # Start all (functions + azurite + nerf)
make up-functions    # Start without GPU (functions + azurite only)
make up-nerf         # Start only NeRF server
make down            # Stop all
make restart         # Restart all
make build           # Rebuild Docker images

# ─── Logs ───
make logs            # Follow all logs
make logs-functions  # Follow Azure Functions logs
make logs-nerf       # Follow NeRF server logs

# ─── NeRF (GPU) ───
make gpu-check                               # Check GPU compatibility
make train MESH=/data/meshes/spine.ply       # Train Nerfacto
make train MESH=/data/meshes/spine.ply METHOD=opennerf  # Train OpenNeRF
make render MODEL=/data/nerf_output/.../step-30000.ckpt # Render orbit video
make export-mesh MODEL=/data/nerf_output/.../step-30000.ckpt

# ─── Testing ───
make test            # Run local stack tests

# ─── Cleanup ───
make clean           # Stop + remove volumes
make clean-images    # Stop + remove images + volumes
```

## Services

### functions (port 7071)

Azure Functions app running locally. Same code that deploys to Azure.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/` | GET | Homepage |
| `/api/health` | GET | Health check |
| `/api/info` | GET | Version info |
| `/api/upload` | POST | Upload image |
| `/api/generate-mesh` | POST | Generate mesh |
| `/api/meshify` | POST | Full pipeline |
| `/api/chat` | POST | VLM chat |
| `/api/chat/render` | POST | Chat + mesh render |

### nerf (port 8765)

GPU-accelerated NeRF training and inference server.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | GPU status + health |
| `/status` | GET | Server state |
| `/load` | POST | Load model checkpoint |
| `/render` | POST | Render view/orbit |
| `/export` | POST | Export mesh/pointcloud |

### azurite (ports 10000-10002)

Microsoft Azure Storage emulator. Provides Blob, Queue, and Table storage locally.

## Data Directory

Place your input files in `data/` (created by `make setup`):

```
data/
├── dicom/           ← DICOM studies go here
├── meshes/          ← Generated meshes (PLY/OBJ)
├── nerf_output/     ← NeRF training outputs
└── gsplat_output/   ← GSplat pipeline outputs
```

Inside containers, this is mounted at `/data/`.

## GPU Setup (RTX 4060)

### 1. Install NVIDIA Container Toolkit

```bash
# Ubuntu/Debian
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 2. Verify

```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

### 3. Check inside meshify3D

```bash
cd local
make gpu-check
```

## VRAM Budget

| Config | Peak VRAM | Headroom (8GB) |
|--------|-----------|----------------|
| Nerfacto (`rtx4060_nerfacto.yaml`) | ~5.5 GB | 2.5 GB |
| OpenNeRF (`rtx4060_opennerf.yaml`) | ~7.2 GB | 0.8 GB |

If you hit OOM with OpenNeRF, increase `downscale_factor` or reduce `batch_size` in the config.

## Troubleshooting

### "port 7071 already in use"
```bash
# Find what's using it
lsof -i :7071
# Or change the port in docker-compose.yml
```

### "GPU not detected in container"
```bash
# Check host GPU
nvidia-smi

# Check Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi

# If that fails → NVIDIA Container Toolkit not installed
```

### "ns-train not found"
The nerfstudio install happens during Docker build. Rebuild:
```bash
make build
```

### Functions container keeps restarting
```bash
make logs-functions
# Check for Python import errors — usually a missing dep
```

### Slow first build
The NeRF container downloads ~8GB (CUDA + PyTorch + nerfstudio). Subsequent builds use Docker cache.
