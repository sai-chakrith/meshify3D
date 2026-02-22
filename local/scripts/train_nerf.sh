#!/usr/bin/env bash
# ============================================================
# NeRF training helper — runs inside the GPU container
# Usage: ./scripts/train_nerf.sh /data/meshes/spine.ply nerfacto
# ============================================================
set -euo pipefail

MESH_PATH="${1:?Usage: train_nerf.sh <mesh_path> [method]}"
METHOD="${2:-nerfacto}"
OUTPUT_DIR="/data/nerf_output"

echo "============================================================"
echo "  meshify3D — NeRF Training (Docker GPU)"
echo "============================================================"
echo "  Mesh:    $MESH_PATH"
echo "  Method:  $METHOD"
echo "  Output:  $OUTPUT_DIR"
echo "============================================================"

# Run inside the nerf container
cd "$(dirname "$0")/.."

docker compose run --rm nerf \
    python -m nerf train \
    --mesh "$MESH_PATH" \
    --method "$METHOD" \
    --output "$OUTPUT_DIR"

echo ""
echo "Training complete! Output in: data/nerf_output/"
echo "Start server:  docker compose up nerf"
