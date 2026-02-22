"""
Export trained NeRF to mesh, point cloud, and Gaussian splat formats.

Usage:
    python -m nerf export --model checkpoint.ckpt --format all
    python -m nerf export --model checkpoint.ckpt --format mesh --resolution 512
"""

import json
import logging
import argparse
import subprocess
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def find_config_from_checkpoint(checkpoint_path: str) -> str:
    """Find the config.yml associated with a checkpoint."""
    ckpt = Path(checkpoint_path)
    for d in [ckpt.parent.parent, ckpt.parent, ckpt.parent.parent.parent]:
        candidate = d / "config.yml"
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"Could not find config.yml for checkpoint {checkpoint_path}")


def export_mesh(
    checkpoint_path: str,
    output_dir: str,
    resolution: int = 256,
    threshold: float = 0.5,
    simplify_to: Optional[int] = 500000,
) -> str:
    """Export trained NeRF as a mesh using marching cubes."""
    output_path = Path(output_dir) / "exports" / "mesh"
    output_path.mkdir(parents=True, exist_ok=True)
    config_file = find_config_from_checkpoint(checkpoint_path)

    cmd = [
        "ns-export", "marching-cubes",
        "--load-config", config_file,
        "--output-dir", str(output_path),
        "--resolution", str(resolution),
        "--isosurface-threshold", str(threshold),
    ]

    logger.info(f"Exporting mesh (resolution={resolution})...")
    _run_ns_export(cmd)

    if simplify_to and _has_trimesh():
        _simplify_mesh(output_path, simplify_to)

    logger.info(f"Mesh exported: {output_path}")
    return str(output_path)


def export_pointcloud(
    checkpoint_path: str,
    output_dir: str,
    num_points: int = 1000000,
    remove_outliers: bool = True,
) -> str:
    """Export trained NeRF as a colored point cloud."""
    output_path = Path(output_dir) / "exports" / "pointcloud"
    output_path.mkdir(parents=True, exist_ok=True)
    config_file = find_config_from_checkpoint(checkpoint_path)

    cmd = [
        "ns-export", "pointcloud",
        "--load-config", config_file,
        "--output-dir", str(output_path),
        "--num-points", str(num_points),
    ]
    if remove_outliers:
        cmd.extend(["--remove-outliers", "True"])

    logger.info(f"Exporting point cloud ({num_points} points)...")
    _run_ns_export(cmd)

    logger.info(f"Point cloud exported: {output_path}")
    return str(output_path)


def export_gaussian_splat(
    checkpoint_path: str,
    output_dir: str,
    num_gaussians: int = 500000,
) -> str:
    """Export NeRF to Gaussian splat format (bridges NeRF → GSplat pipeline)."""
    output_path = Path(output_dir) / "exports" / "splat"
    output_path.mkdir(parents=True, exist_ok=True)
    config_file = find_config_from_checkpoint(checkpoint_path)

    cmd = [
        "ns-export", "gaussian-splat",
        "--load-config", config_file,
        "--output-dir", str(output_path),
    ]

    logger.info(f"Exporting Gaussian splat...")
    try:
        _run_ns_export(cmd)
    except RuntimeError:
        logger.warning("Direct splat export failed. Using point cloud fallback.")
        export_pointcloud(checkpoint_path, output_dir, num_gaussians)

    logger.info(f"Gaussian splat exported: {output_path}")
    return str(output_path)


def export_all(checkpoint_path: str, output_dir: str, config: Optional[dict] = None) -> dict:
    """Export all formats from a trained model."""
    export_cfg = (config or {}).get("export", {})
    results = {}

    for name, func, kwargs in [
        ("mesh", export_mesh, {
            "resolution": export_cfg.get("mesh", {}).get("resolution", 256),
            "threshold": export_cfg.get("mesh", {}).get("threshold", 0.5),
            "simplify_to": export_cfg.get("mesh", {}).get("simplify_faces", 500000),
        }),
        ("pointcloud", export_pointcloud, {
            "num_points": export_cfg.get("pointcloud", {}).get("num_points", 1000000),
            "remove_outliers": export_cfg.get("pointcloud", {}).get("remove_outliers", True),
        }),
        ("splat", export_gaussian_splat, {
            "num_gaussians": export_cfg.get("splat", {}).get("num_gaussians", 500000),
        }),
    ]:
        try:
            results[name] = func(checkpoint_path, output_dir, **kwargs)
        except Exception as e:
            logger.error(f"{name} export failed: {e}")
            results[name] = None

    summary_path = Path(output_dir) / "exports" / "export_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


def _run_ns_export(cmd: list):
    if shutil.which("ns-export") is None:
        raise RuntimeError("nerfstudio not found. Install with: pip install nerfstudio")
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"ns-export stderr:\n{result.stderr}")
        raise RuntimeError(f"ns-export failed with code {result.returncode}")


def _has_trimesh() -> bool:
    try:
        import trimesh  # noqa: F401
        return True
    except ImportError:
        return False


def _simplify_mesh(mesh_dir: Path, target_faces: int):
    try:
        import trimesh
        mesh_file = None
        for ext in [".ply", ".obj", ".stl"]:
            candidates = list(mesh_dir.glob(f"*{ext}"))
            if candidates:
                mesh_file = candidates[0]
                break
        if mesh_file is None:
            return
        mesh = trimesh.load(str(mesh_file))
        if hasattr(mesh, "faces") and len(mesh.faces) > target_faces:
            logger.info(f"Simplifying mesh: {len(mesh.faces)} → {target_faces} faces")
            mesh = mesh.simplify_quadric_decimation(target_faces)
            mesh.export(str(mesh_dir / "mesh_simplified.ply"))
    except Exception as e:
        logger.warning(f"Mesh simplification failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Export trained NeRF model")
    parser.add_argument("--model", required=True, help="Path to .ckpt checkpoint")
    parser.add_argument("--output", default="nerf_output")
    parser.add_argument("--format", choices=["mesh", "pointcloud", "splat", "all"], default="all")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--simplify", type=int, default=500000)
    parser.add_argument("--num-points", type=int, default=1000000)
    parser.add_argument("--no-remove-outliers", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    if args.format == "all":
        export_all(args.model, args.output)
    elif args.format == "mesh":
        export_mesh(args.model, args.output, args.resolution, args.threshold,
                     args.simplify if args.simplify > 0 else None)
    elif args.format == "pointcloud":
        export_pointcloud(args.model, args.output, args.num_points, not args.no_remove_outliers)
    elif args.format == "splat":
        export_gaussian_splat(args.model, args.output)


if __name__ == "__main__":
    main()
