# Deployment Guide

> Deploy Meshify 3D as an Azure Function, Docker container, or local development server.

---

## Table of Contents

1. [Local Development](#local-development)
2. [Azure Functions](#azure-functions)
3. [Docker](#docker)
4. [GPU Cluster (Training)](#gpu-cluster-training)
5. [Environment Variables](#environment-variables)
6. [CI / CD](#cicd)
7. [Monitoring](#monitoring)

---

## Local Development

### Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.10+ | Runtime |
| Azure Functions Core Tools | 4.x | `func start` |
| CUDA Toolkit | 11.8+ | GPU training (optional) |
| Node.js | 18+ | Azure Functions host |
| nerfstudio | 1.1+ | NeRF backend (optional) |

### Quick Start

```bash
# 1. Clone and enter the repo
cd meshify3D

# 2. Create virtual environment
python -m venv .venv && source .venv/bin/activate

# 3. Install Azure Functions deps
pip install -r requirements.txt

# 4. Install pipeline deps
pip install -r Scripts/GaussianSplatting/requirements.txt
pip install -e Scripts/GaussianSplatting

# 5. Install LLM deps (optional)
pip install -r Scripts/LLM/medical_llm/requirements.txt

# 6. Copy local settings
cp local.settings.json.example local.settings.json

# 7. Start the Functions host
func start
```

The API is now available at `http://localhost:7071/api/`.

### Running the Pipeline Directly

```bash
cd Scripts/GaussianSplatting

python scripts/run_pipeline.py \
  --input /path/to/dicom_dir \
  --output /path/to/output \
  --method both \
  --device cuda
```

---

## Azure Functions

### Project Layout

```
meshify3D/
├── function_app.py       ← entry point
├── host.json             ← host config
├── local.settings.json   ← secrets (not committed)
├── requirements.txt      ← Python deps
└── static/
    └── index.html
```

### host.json

```json
{
  "version": "2.0",
  "logging": {
    "applicationInsights": {
      "samplingSettings": { "isEnabled": true, "excludedTypes": "Request" }
    }
  },
  "extensionBundle": {
    "id": "Microsoft.Azure.Functions.ExtensionBundle",
    "version": "[4.*, 5.0.0)"
  },
  "extensions": {
    "http": { "routePrefix": "api" }
  }
}
```

### Deploying to Azure

```bash
# Login
az login

# Create resources (once)
az group create --name meshify-rg --location eastus
az storage account create --name meshifystore --resource-group meshify-rg --sku Standard_LRS
az functionapp create \
  --name meshify3d-func \
  --resource-group meshify-rg \
  --storage-account meshifystore \
  --consumption-plan-location eastus \
  --runtime python \
  --runtime-version 3.10 \
  --functions-version 4 \
  --os-type Linux

# Set environment variables
az functionapp config appsettings set \
  --name meshify3d-func \
  --resource-group meshify-rg \
  --settings GEMINI_API_KEY=<key>

# Deploy
func azure functionapp publish meshify3d-func
```

### Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/api/` | Static homepage |
| POST | `/api/upload` | Upload image |
| POST | `/api/generate-mesh` | Generate mesh from volume |
| POST | `/api/meshify` | Full pipeline |
| GET | `/api/health` | Health check |
| GET | `/api/info` | Version info |
| POST | `/api/chat` | VLM chat |
| POST | `/api/chat/render` | Chat + mesh render |

---

## Docker

### Docker Local Dev Environment

The `local/` directory provides a complete 3-service Docker Compose stack:

```bash
cd local
make setup   # Creates data dirs and .env file
make up      # Starts functions + azurite + nerf (GPU)
```

Services:
- **functions** (:7071) — Azure Functions app (same code as production)
- **azurite** (:10000-10002) — Azure Storage emulator
- **nerf** (:8765) — GPU NeRF training + serving (RTX 4060 optimised)

See [local/README.md](../../../local/README.md) for full setup instructions, GPU configuration, and all Makefile commands.

### Dockerfile (CPU inference only)

```dockerfile
FROM mcr.microsoft.com/azure-functions/python:4-python3.10

ENV AzureWebJobsScriptRoot=/home/site/wwwroot \
    AzureFunctionsJobHost__Logging__Console__IsEnabled=true

COPY requirements.txt /home/site/wwwroot/
RUN pip install --no-cache-dir -r /home/site/wwwroot/requirements.txt

COPY . /home/site/wwwroot/
```

### Build & Run

```bash
docker build -t meshify3d:latest .
docker run -p 7071:80 \
  -e GEMINI_API_KEY=<key> \
  meshify3d:latest
```

### GPU Training Container

```dockerfile
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

RUN apt-get update && apt-get install -y python3.10 python3-pip git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY Scripts/GaussianSplatting/ ./
RUN pip install --no-cache-dir -r requirements.txt && pip install -e .

# Install nerfstudio (optional)
RUN pip install nerfstudio>=1.1.0

ENTRYPOINT ["python", "scripts/run_pipeline.py"]
```

```bash
docker build -f Dockerfile.gpu -t meshify3d-train:latest .

docker run --gpus all \
  -v /data/dicom:/input:ro \
  -v /data/output:/output \
  meshify3d-train:latest \
  --input /input --output /output --method both
```

---

## Standalone NeRF Module

The `nerf/` module at the project root provides a self-contained GPU NeRF workflow:

```bash
# Train from mesh
python -m nerf train --data-dir ./data --mesh ./meshes/spine.ply

# Render orbit video
python -m nerf render --model ./outputs/patient_001 --camera orbit

# Export mesh/point cloud
python -m nerf export --model ./outputs/patient_001 --format ply

# Start HTTP inference server
python -m nerf serve --model ./outputs/patient_001 --port 8765
```

Optimised for RTX 4060 8GB via configs in `nerf/configs/`.

---

## GPU Cluster (Training)

### SLURM Example

```bash
#!/bin/bash
#SBATCH --job-name=meshify-train
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out

module load cuda/11.8 python/3.10

source .venv/bin/activate

python scripts/run_pipeline.py \
  --input "$INPUT_DIR" \
  --output "$OUTPUT_DIR" \
  --method both \
  --num-gsplat-iterations 30000 \
  --num-nerf-iterations 30000 \
  --device cuda
```

### AWS Batch / SageMaker

Use the GPU Docker image as a SageMaker Processing job:

```python
from sagemaker.processing import ScriptProcessor

processor = ScriptProcessor(
    image_uri="<ECR_URI>/meshify3d-train:latest",
    role=role,
    instance_type="ml.g5.xlarge",
    instance_count=1,
)
processor.run(
    arguments=["--input", "/opt/ml/input", "--output", "/opt/ml/output", "--method", "both"],
)
```

---

## Environment Variables

| Variable | Required | Default | Notes |
|----------|----------|---------|-------|
| `GEMINI_API_KEY` | For VLM | — | Google AI Studio key |
| `OLLAMA_HOST` | No | `http://localhost:11434` | Local Ollama |
| `LLM_PROVIDER` | No | `gemini` | `gemini` or `ollama` |
| `LLM_MODEL` | No | `gemini-1.5-pro` | |
| `AzureWebJobsStorage` | Azure only | — | Storage connection string |
| `FUNCTIONS_WORKER_RUNTIME` | Azure only | `python` | |
| `WANDB_API_KEY` | No | — | W&B logging |
| `NERFSTUDIO_METHOD_CONFIGS` | No | — | Custom nerfstudio config path |

These can be placed in `local.settings.json` (local dev) or set via `az functionapp config appsettings`.

---

## CI/CD

### GitHub Actions (example)

```yaml
name: Deploy Meshify 3D

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.10"

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Run tests
        run: python -m pytest tests/ -v

      - name: Deploy to Azure Functions
        uses: Azure/functions-action@v1
        with:
          app-name: meshify3d-func
          package: .
          publish-profile: ${{ secrets.AZURE_PUBLISH_PROFILE }}
```

---

## Monitoring

### Azure Application Insights

Enabled automatically via `host.json`. View in the Azure Portal:

- **Live Metrics** — real-time request rates and failures
- **Failures** — exception stack traces
- **Performance** — end-to-end latency per endpoint

### Custom Metrics

The pipeline logs structured output. Redirect to Application Insights with:

```python
import logging
logger = logging.getLogger("meshify3d")
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(handler)
```

### Health Check

```bash
curl https://<app>.azurewebsites.net/api/health
# → {"status": "healthy", "version": "1.0.0"}
```
