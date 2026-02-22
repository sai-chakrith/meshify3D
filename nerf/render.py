"""
NeRF rendering — orbit videos, single views, custom camera paths.

Usage:
    python -m nerf render --model checkpoint.ckpt --mode orbit
    python -m nerf render --model checkpoint.ckpt --mode single --azimuth 45 --elevation 30
"""

import json
import math
import logging
import argparse
import subprocess
import shutil
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def generate_camera_path(
    num_frames: int = 120,
    radius: float = 2.0,
    elevation: float = 30.0,
    output_path: Optional[str] = None,
    image_size: Tuple[int, int] = (512, 512),
) -> dict:
    """Generate a smooth orbit camera path for rendering."""
    width, height = image_size
    fov = 50.0
    elev_rad = math.radians(elevation)

    keyframes = []
    for i in range(num_frames):
        t = i / num_frames
        azimuth = 2 * math.pi * t
        elev = elev_rad + math.radians(10) * math.sin(2 * math.pi * t)

        x = radius * math.cos(elev) * math.cos(azimuth)
        y = radius * math.cos(elev) * math.sin(azimuth)
        z = radius * math.sin(elev)

        pos = np.array([x, y, z])
        forward = -pos / np.linalg.norm(pos)
        right = np.cross(forward, np.array([0, 0, 1]))
        if np.linalg.norm(right) < 1e-6:
            right = np.cross(forward, np.array([0, 1, 0]))
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)

        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -forward
        c2w[:3, 3] = pos

        keyframes.append({
            "camera_to_world": c2w.flatten().tolist(),
            "fov": fov,
            "aspect": width / height,
        })

    camera_path = {
        "camera_type": "perspective",
        "render_height": height,
        "render_width": width,
        "camera_path": keyframes,
        "fps": 30,
        "seconds": num_frames / 30.0,
    }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(camera_path, f, indent=2)
        logger.info(f"Camera path saved: {output_path}")

    return camera_path


def render_from_checkpoint(
    checkpoint_path: str,
    output_dir: str,
    mode: str = "orbit",
    camera_path_file: Optional[str] = None,
    num_frames: int = 120,
    resolution: Tuple[int, int] = (512, 512),
) -> str:
    """Render from a trained nerfstudio checkpoint."""
    output_path = Path(output_dir) / "renders"
    output_path.mkdir(parents=True, exist_ok=True)

    checkpoint = Path(checkpoint_path)

    # Find config.yml relative to checkpoint
    config_file = None
    for parent in [checkpoint.parent.parent, checkpoint.parent, checkpoint.parent.parent.parent]:
        candidate = parent / "config.yml"
        if candidate.exists():
            config_file = candidate
            break

    if config_file is None:
        raise FileNotFoundError(f"config.yml not found near {checkpoint_path}")

    if mode in ("orbit", "spiral"):
        cam_path = output_path / "camera_path.json"
        generate_camera_path(
            num_frames=num_frames, output_path=str(cam_path), image_size=resolution,
        )
        camera_path_file = str(cam_path)

    if camera_path_file is None and mode == "custom":
        raise ValueError("--camera-path required for 'custom' mode")

    if shutil.which("ns-render") is None:
        raise RuntimeError("nerfstudio not found. Install with: pip install nerfstudio")

    render_output = output_path / f"render_{mode}"

    cmd = [
        "ns-render", "camera-path",
        "--load-config", str(config_file),
        "--camera-path-filename", str(camera_path_file),
        "--output-path", str(render_output / "render.mp4"),
        "--rendered-output-names", "rgb",
    ]

    logger.info(f"Rendering {num_frames} frames ({mode})...")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"ns-render failed:\n{result.stderr}")
        raise RuntimeError(f"ns-render exited with code {result.returncode}")

    logger.info(f"Render complete: {render_output}")
    return str(render_output)


def render_single_view(
    checkpoint_path: str,
    output_path: str,
    azimuth: float = 0.0,
    elevation: float = 30.0,
    radius: float = 2.0,
    resolution: Tuple[int, int] = (512, 512),
) -> str:
    """Render a single view from a trained model."""
    cam_path_file = Path(output_path).parent / "_temp_single_cam.json"
    width, height = resolution
    fov = 50.0

    az_rad = math.radians(azimuth)
    el_rad = math.radians(elevation)

    x = radius * math.cos(el_rad) * math.cos(az_rad)
    y = radius * math.cos(el_rad) * math.sin(az_rad)
    z = radius * math.sin(el_rad)

    pos = np.array([x, y, z])
    forward = -pos / np.linalg.norm(pos)
    right = np.cross(forward, np.array([0, 0, 1]))
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, np.array([0, 1, 0]))
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -forward
    c2w[:3, 3] = pos

    camera_path = {
        "camera_type": "perspective",
        "render_height": height,
        "render_width": width,
        "camera_path": [{
            "camera_to_world": c2w.flatten().tolist(),
            "fov": fov,
            "aspect": width / height,
        }],
    }

    cam_path_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cam_path_file, "w") as f:
        json.dump(camera_path, f)

    result = render_from_checkpoint(
        checkpoint_path=checkpoint_path,
        output_dir=str(Path(output_path).parent),
        mode="custom",
        camera_path_file=str(cam_path_file),
        num_frames=1,
        resolution=resolution,
    )

    cam_path_file.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Render from trained NeRF model")
    parser.add_argument("--model", required=True, help="Path to .ckpt checkpoint")
    parser.add_argument("--output", default="nerf_output")
    parser.add_argument("--mode", choices=["orbit", "spiral", "single", "custom"], default="orbit")
    parser.add_argument("--camera-path", help="JSON camera path (custom mode)")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--resolution", type=int, nargs=2, default=[512, 512])
    parser.add_argument("--azimuth", type=float, default=0.0)
    parser.add_argument("--elevation", type=float, default=30.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    if args.mode == "single":
        import os
        render_single_view(
            checkpoint_path=args.model,
            output_path=os.path.join(args.output, "renders", "single.png"),
            azimuth=args.azimuth, elevation=args.elevation,
            resolution=tuple(args.resolution),
        )
    else:
        render_from_checkpoint(
            checkpoint_path=args.model,
            output_dir=args.output,
            mode=args.mode,
            camera_path_file=args.camera_path,
            num_frames=args.frames,
            resolution=tuple(args.resolution),
        )


if __name__ == "__main__":
    main()
