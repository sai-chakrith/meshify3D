"""
NeRF training script for RTX 4060 8GB.

Usage:
    python -m nerf train --mesh output/meshes/cervical_spine.ply --output nerf_output/
    python -m nerf train --data nerf_data/ --output nerf_output/
    python -m nerf train --gsplat-dir output/gaussian_splatting/ --output nerf_output/
    python -m nerf train --mesh output/meshes/C5.ply --method opennerf --output nerf_output/
"""

import json
import time
import shutil
import logging
import argparse
import subprocess
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

NERF_DIR = Path(__file__).parent
CONFIGS_DIR = NERF_DIR / "configs"


def load_config(method: str) -> dict:
    """Load YAML config for the given method."""
    config_map = {
        "nerfacto": CONFIGS_DIR / "rtx4060_nerfacto.yaml",
        "opennerf": CONFIGS_DIR / "rtx4060_opennerf.yaml",
    }
    config_path = config_map.get(method)
    if config_path is None or not config_path.exists():
        raise ValueError(f"Unknown method '{method}'. Available: {list(config_map.keys())}")
    with open(config_path) as f:
        return yaml.safe_load(f)


def prepare_data(
    mesh_path: Optional[str] = None,
    data_dir: Optional[str] = None,
    gsplat_dir: Optional[str] = None,
    output_dir: str = "nerf_output",
    num_views: int = 100,
    resolution: tuple = (512, 512),
) -> str:
    """Prepare nerfstudio-compatible dataset from various inputs."""
    from .utils.data_converter import render_mesh_views, convert_gsplat_views

    data_path = Path(output_dir) / "data"

    if data_dir is not None:
        data_path = Path(data_dir)
        if not (data_path / "transforms.json").exists():
            raise FileNotFoundError(f"No transforms.json in {data_dir}")
        logger.info(f"Using existing dataset: {data_path}")
        return str(data_path)

    if gsplat_dir is not None:
        logger.info(f"Converting GSplat views from: {gsplat_dir}")
        return convert_gsplat_views(gsplat_dir, str(data_path))

    if mesh_path is not None:
        logger.info(f"Rendering views from mesh: {mesh_path}")
        return render_mesh_views(
            mesh_path=mesh_path,
            output_dir=str(data_path),
            num_views=num_views,
            resolution=resolution,
        )

    raise ValueError("Provide one of: --mesh, --data, or --gsplat-dir")


def train_nerfstudio(
    data_dir: str,
    output_dir: str,
    method: str = "nerfacto",
    config: Optional[dict] = None,
    timestamp: Optional[str] = None,
) -> str:
    """
    Train a NeRF model using nerfstudio CLI.
    Returns path to the trained model checkpoint.
    """
    if config is None:
        config = load_config(method)

    output_path = Path(output_dir) / "models"
    output_path.mkdir(parents=True, exist_ok=True)

    if timestamp is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")

    experiment_name = f"meshify3d_{method}_{timestamp}"

    training_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    cmd = [
        "ns-train", method,
        "--data", str(data_dir),
        "--output-dir", str(output_path),
        "--experiment-name", experiment_name,
        "--max-num-iterations", str(training_cfg.get("max_iterations", 30000)),
        "--pipeline.datamanager.train-num-rays-per-batch", str(training_cfg.get("batch_size", 4096)),
        "--vis", "viewer+tensorboard",
        "--viewer.quit-on-train-completion", "True",
    ]

    if config.get("hardware", {}).get("mixed_precision", True):
        cmd.extend(["--mixed-precision", "True"])

    downscale = data_cfg.get("downscale_factor", 1)
    if downscale > 1:
        cmd.extend(["--pipeline.datamanager.dataparser.downscale-factor", str(downscale)])

    if method == "nerfacto":
        cmd.extend([
            "--pipeline.model.num-nerf-samples-per-ray", str(model_cfg.get("num_nerf_samples", 48)),
            "--pipeline.model.hidden-dim", str(model_cfg.get("hidden_dim", 64)),
            "--pipeline.model.max-res", str(model_cfg.get("max_resolution", 2048)),
            "--pipeline.model.log2-hashmap-size", str(model_cfg.get("log2_hashmap_size", 19)),
            "--pipeline.model.appearance-embed-dim", str(model_cfg.get("appearance_embed_dim", 32)),
        ])

    cmd.extend([
        "--optimizers.fields.optimizer.lr", str(training_cfg.get("lr_init", 1e-2)),
    ])

    logger.info(f"Starting nerfstudio training:")
    logger.info(f"  Method: {method}")
    logger.info(f"  Data: {data_dir}")
    logger.info(f"  Output: {output_path / experiment_name}")
    logger.info(f"  Max iterations: {training_cfg.get('max_iterations', 30000)}")
    logger.info(f"  Batch size: {training_cfg.get('batch_size', 4096)} rays")
    logger.info(f"  Command: {' '.join(cmd)}")

    if shutil.which("ns-train") is None:
        logger.error(
            "nerfstudio not found! Install with:\n"
            "  pip install nerfstudio\n"
            "Or:\n"
            "  git clone https://github.com/nerfstudio-project/nerfstudio.git\n"
            "  cd nerfstudio && pip install -e ."
        )
        raise RuntimeError("nerfstudio CLI (ns-train) not found in PATH")

    try:
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        for line in process.stdout:
            line = line.strip()
            if line:
                print(f"  [ns-train] {line}")
        process.wait()
        if process.returncode != 0:
            raise RuntimeError(f"ns-train exited with code {process.returncode}")
    except FileNotFoundError:
        raise RuntimeError("ns-train command not found. Install nerfstudio first.")

    model_dir = output_path / experiment_name / method
    checkpoint = _find_latest_checkpoint(model_dir)
    logger.info(f"Training complete! Checkpoint: {checkpoint}")
    return str(checkpoint) if checkpoint else str(model_dir)


def _find_latest_checkpoint(model_dir: Path) -> Optional[Path]:
    """Find the latest checkpoint in the model directory."""
    if not model_dir.exists():
        return None
    for subdir in sorted(model_dir.iterdir(), reverse=True):
        if subdir.is_dir():
            ckpt_dir = subdir / "nerfstudio_models"
            if ckpt_dir.exists():
                ckpts = sorted(ckpt_dir.glob("step-*.ckpt"))
                if ckpts:
                    return ckpts[-1]
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Train NeRF on meshify3D data (RTX 4060 optimized)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--mesh", help="Path to mesh file (PLY/OBJ/STL)")
    input_group.add_argument("--data", help="Path to nerfstudio dataset")
    input_group.add_argument("--gsplat-dir", help="Path to GSplat pipeline output")

    parser.add_argument("--method", choices=["nerfacto", "opennerf"], default="nerfacto")
    parser.add_argument("--output", default="nerf_output")
    parser.add_argument("--num-views", type=int, default=100)
    parser.add_argument("--resolution", type=int, nargs=2, default=[512, 512])
    parser.add_argument("--iterations", type=int, help="Override max iterations")
    parser.add_argument("--batch-size", type=int, help="Override rays per batch")
    parser.add_argument("--gpu-check", action="store_true", help="Check GPU and exit")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.gpu_check:
        from .utils.gpu_monitor import check_gpu_compatibility
        print(json.dumps(check_gpu_compatibility(), indent=2))
        return

    try:
        from .utils.gpu_monitor import GPUMonitor
        GPUMonitor().log_status()
    except Exception:
        pass

    config = load_config(args.method)
    if args.iterations:
        config["training"]["max_iterations"] = args.iterations
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size

    logger.info("=" * 60)
    logger.info("STEP 1: Preparing dataset")
    logger.info("=" * 60)

    data_dir = prepare_data(
        mesh_path=args.mesh, data_dir=args.data, gsplat_dir=args.gsplat_dir,
        output_dir=args.output, num_views=args.num_views,
        resolution=tuple(args.resolution),
    )

    logger.info("=" * 60)
    logger.info(f"STEP 2: Training {args.method}")
    logger.info("=" * 60)

    checkpoint = train_nerfstudio(
        data_dir=data_dir, output_dir=args.output,
        method=args.method, config=config,
    )

    logger.info("=" * 60)
    logger.info("DONE!")
    logger.info(f"  Checkpoint: {checkpoint}")
    logger.info(f"  Render:     python -m nerf render --model {checkpoint}")
    logger.info(f"  Export:     python -m nerf export --model {checkpoint}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
