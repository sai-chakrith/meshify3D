#!/usr/bin/env bash
# ============================================================
# meshify3D — Local Setup Script
# Run once to configure the local Docker environment.
# Usage: ./scripts/setup.sh
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOCAL_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_DIR="$(dirname "$LOCAL_DIR")"

echo "============================================================"
echo "  meshify3D — Local Development Setup"
echo "============================================================"
echo ""

# 1. Create .env from example if missing
if [ ! -f "$LOCAL_DIR/.env" ]; then
    cp "$LOCAL_DIR/.env.example" "$LOCAL_DIR/.env"
    echo "[OK] Created .env from .env.example"
    echo "     → Edit local/.env and add your GEMINI_API_KEY"
else
    echo "[OK] .env already exists"
fi

# 2. Create data directories
mkdir -p "$PROJECT_DIR/data/dicom"
mkdir -p "$PROJECT_DIR/data/meshes"
mkdir -p "$PROJECT_DIR/data/nerf_output"
mkdir -p "$PROJECT_DIR/data/gsplat_output"
echo "[OK] Created data directories"

# 3. Check Docker
if ! command -v docker &>/dev/null; then
    echo "[ERROR] Docker not found. Install Docker Desktop first."
    exit 1
fi
echo "[OK] Docker found: $(docker --version)"

# 4. Check Docker Compose
if docker compose version &>/dev/null; then
    echo "[OK] Docker Compose found: $(docker compose version --short)"
else
    echo "[ERROR] Docker Compose not found. Update Docker Desktop."
    exit 1
fi

# 5. Check NVIDIA Container Toolkit (optional, for GPU)
if command -v nvidia-smi &>/dev/null; then
    echo "[OK] NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/     /'
    
    if docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi &>/dev/null 2>&1; then
        echo "[OK] NVIDIA Container Toolkit working"
    else
        echo "[WARN] NVIDIA Container Toolkit not configured."
        echo "       GPU container (nerf) will not work."
        echo "       Install: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
    fi
else
    echo "[INFO] No NVIDIA GPU detected — NeRF container will not be available."
    echo "       Azure Functions container works fine without GPU."
fi

echo ""
echo "============================================================"
echo "  Setup complete! Next steps:"
echo ""
echo "  1. Edit local/.env with your API keys"
echo "  2. cd local && docker compose up -d"
echo "  3. Open http://localhost:7071/api/"
echo ""
echo "  GPU NeRF training:"
echo "    docker compose run nerf python -m nerf train \\"
echo "      --mesh /data/meshes/spine.ply --output /data/nerf_output"
echo "============================================================"
