"""
Converts meshify3D pipeline outputs to nerfstudio-compatible datasets.

Pipeline output structure:
    output/
    ├── meshes/          (PLY/OBJ files)
    ├── segmentation/    (NIfTI masks)
    ├── views/           (rendered images from GSplat stage)
    └── fracture/        (fracture detection results)

Nerfstudio expected structure:
    data/
    ├── images/          (PNG files)
    ├── transforms.json  (camera poses)
    └── colmap/          (optional sparse reconstruction)
"""

import json
import math
import logging
import shutil
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import trimesh
    TRIMESH_AVAILABLE = True
except ImportError:
    TRIMESH_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


def generate_orbit_cameras(
    num_views: int = 100,
    radius: float = 2.0,
    elevation_range: Tuple[float, float] = (-30.0, 60.0),
    num_rings: int = 5,
    image_width: int = 512,
    image_height: int = 512,
    fov_degrees: float = 50.0,
) -> List[dict]:
    """
    Generate orbit camera poses around the origin.
    Returns list of camera dicts compatible with nerfstudio transforms.json.
    """
    cameras = []
    views_per_ring = num_views // num_rings
    elevations = np.linspace(
        math.radians(elevation_range[0]),
        math.radians(elevation_range[1]),
        num_rings,
    )

    idx = 0
    for elev in elevations:
        for i in range(views_per_ring):
            azimuth = (2 * math.pi * i) / views_per_ring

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

            cameras.append({
                "file_path": f"images/frame_{idx:05d}.png",
                "transform_matrix": c2w.tolist(),
            })
            idx += 1

    return cameras


def render_mesh_views(
    mesh_path: str,
    output_dir: str,
    num_views: int = 100,
    resolution: Tuple[int, int] = (512, 512),
    radius: Optional[float] = None,
) -> str:
    """
    Render a mesh from multiple viewpoints and create transforms.json.
    Returns path to the nerfstudio-compatible dataset.
    """
    if not TRIMESH_AVAILABLE:
        raise ImportError("trimesh is required: pip install trimesh[easy]")
    if not PIL_AVAILABLE:
        raise ImportError("Pillow is required: pip install Pillow")

    mesh_path = Path(mesh_path)
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading mesh: {mesh_path}")
    mesh = trimesh.load(str(mesh_path), force='mesh')

    if radius is None:
        extents = mesh.bounding_box.extents
        radius = float(np.max(extents)) * 1.5
        logger.info(f"Auto-computed camera radius: {radius:.3f}")

    centroid = mesh.centroid
    mesh.apply_translation(-centroid)

    width, height = resolution
    cameras = generate_orbit_cameras(
        num_views=num_views,
        radius=radius,
        image_width=width,
        image_height=height,
    )

    logger.info(f"Rendering {num_views} views at {width}x{height}...")
    scene = trimesh.Scene(mesh)

    for i, cam in enumerate(cameras):
        c2w = np.array(cam["transform_matrix"])
        scene.camera_transform = c2w.copy()
        scene.camera.resolution = [width, height]
        scene.camera.fov = [50.0, 50.0]

        try:
            png_data = scene.save_image(resolution=[width, height], visible=False)
            image_path = images_dir / f"frame_{i:05d}.png"
            with open(image_path, "wb") as f:
                f.write(png_data)
        except Exception as e:
            logger.warning(f"Render failed for view {i}: {e}. Creating placeholder.")
            img = Image.new("RGB", (width, height), color=(64, 64, 64))
            img.save(images_dir / f"frame_{i:05d}.png")

        if (i + 1) % 20 == 0:
            logger.info(f"  Rendered {i + 1}/{num_views} views")

    fov_rad = math.radians(50.0)
    focal = (width / 2) / math.tan(fov_rad / 2)

    transforms = {
        "camera_model": "OPENCV",
        "fl_x": focal,
        "fl_y": focal,
        "cx": width / 2.0,
        "cy": height / 2.0,
        "w": width,
        "h": height,
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "aabb_scale": 4,
        "frames": cameras,
    }

    transforms_path = output_dir / "transforms.json"
    with open(transforms_path, "w") as f:
        json.dump(transforms, f, indent=2)

    logger.info(f"Dataset created: {output_dir} ({num_views} images)")
    return str(output_dir)


def convert_gsplat_views(
    gsplat_output_dir: str,
    nerf_data_dir: str,
) -> str:
    """
    Convert existing GSplat training views to nerfstudio format.
    Reuses images and camera poses from the GSplat pipeline stage.
    """
    gsplat_dir = Path(gsplat_output_dir)
    nerf_dir = Path(nerf_data_dir)
    images_dir = nerf_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    cameras_file = gsplat_dir / "cameras.json"
    if not cameras_file.exists():
        cameras_file = gsplat_dir / "views" / "cameras.json"
    if not cameras_file.exists():
        raise FileNotFoundError(
            f"No cameras.json found in {gsplat_dir}. "
            "Run the GSplat pipeline first or use render_mesh_views()."
        )

    with open(cameras_file) as f:
        gsplat_cameras = json.load(f)

    gsplat_images = gsplat_dir / "views" / "images"
    if not gsplat_images.exists():
        gsplat_images = gsplat_dir / "images"

    frames = []
    for i, img_file in enumerate(sorted(gsplat_images.glob("*.png"))):
        dest = images_dir / f"frame_{i:05d}.png"
        shutil.copy2(img_file, dest)

        if isinstance(gsplat_cameras, list) and i < len(gsplat_cameras):
            cam = gsplat_cameras[i]
            c2w = cam.get("transform_matrix", cam.get("c2w", np.eye(4).tolist()))
        else:
            c2w = np.eye(4).tolist()

        frames.append({
            "file_path": f"images/frame_{i:05d}.png",
            "transform_matrix": c2w,
        })

    if isinstance(gsplat_cameras, list) and len(gsplat_cameras) > 0:
        first_cam = gsplat_cameras[0]
        fl_x = first_cam.get("fl_x", first_cam.get("focal_length", 525.0))
        fl_y = first_cam.get("fl_y", fl_x)
        cx = first_cam.get("cx", 256.0)
        cy = first_cam.get("cy", 256.0)
        w = first_cam.get("w", first_cam.get("width", 512))
        h = first_cam.get("h", first_cam.get("height", 512))
    else:
        fl_x = fl_y = 525.0
        cx, cy = 256.0, 256.0
        w, h = 512, 512

    transforms = {
        "camera_model": "OPENCV",
        "fl_x": fl_x, "fl_y": fl_y,
        "cx": cx, "cy": cy,
        "w": w, "h": h,
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "aabb_scale": 4,
        "frames": frames,
    }

    with open(nerf_dir / "transforms.json", "w") as f:
        json.dump(transforms, f, indent=2)

    logger.info(f"Converted {len(frames)} GSplat views to nerfstudio format: {nerf_dir}")
    return str(nerf_dir)


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Convert mesh to nerfstudio dataset")
    parser.add_argument("--mesh", required=True, help="Path to mesh file (PLY/OBJ/STL)")
    parser.add_argument("--output", required=True, help="Output dataset directory")
    parser.add_argument("--num-views", type=int, default=100)
    parser.add_argument("--resolution", type=int, nargs=2, default=[512, 512])
    parser.add_argument("--radius", type=float, default=None)
    args = parser.parse_args()

    render_mesh_views(
        mesh_path=args.mesh,
        output_dir=args.output,
        num_views=args.num_views,
        resolution=tuple(args.resolution),
        radius=args.radius,
    )
