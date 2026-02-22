"""
Nerfstudio Dataset Adapter

Converts the meshify3D pipeline's camera/image data into the format
expected by nerfstudio for NeRF training. Handles transforms.json
generation, image directory setup, and camera intrinsic/extrinsic
conversion.

nerfstudio expects data in one of several formats. We use the
'nerfstudio' dataparser format which reads a transforms.json file
containing camera-to-world matrices, intrinsics, and image paths.
"""

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


@dataclass
class NerfstudioFrame:
    """Single frame entry for nerfstudio transforms.json."""
    file_path: str
    transform_matrix: np.ndarray  # 4x4 camera-to-world
    fl_x: float                   # focal length x (pixels)
    fl_y: float                   # focal length y (pixels)
    cx: float                     # principal point x
    cy: float                     # principal point y
    w: int                        # image width
    h: int                        # image height

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to nerfstudio JSON frame entry."""
        return {
            "file_path": self.file_path,
            "transform_matrix": self.transform_matrix.tolist(),
            "fl_x": self.fl_x,
            "fl_y": self.fl_y,
            "cx": self.cx,
            "cy": self.cy,
            "w": self.w,
            "h": self.h,
        }


class NerfDatasetAdapter:
    """
    Converts meshify3D pipeline data into nerfstudio-compatible format.

    nerfstudio's data pipeline expects:
      - A directory of images
      - A transforms.json with per-frame camera-to-world matrices
        and intrinsics (fl_x, fl_y, cx, cy, w, h)

    This adapter can ingest:
      1. Our existing ViewGenerator cameras + rendered images
      2. An existing transforms.json (GSplat format) and convert it
      3. Raw camera lists from the pipeline

    Attributes:
        output_dir: Root directory for the nerfstudio dataset
    """

    def __init__(self, output_dir: Union[str, Path]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames: List[NerfstudioFrame] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def from_pipeline_cameras(
        self,
        cameras: List,
        images: List[np.ndarray],
        copy_images: bool = True,
    ) -> Path:
        """
        Build nerfstudio dataset from pipeline CameraParameters + images.

        Args:
            cameras: List of CameraParameters from view_generator
            images:  List of rendered images (H, W, 3) uint8
            copy_images: Whether to write image files to output

        Returns:
            Path to the generated transforms.json
        """
        images_dir = self.output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        self.frames = []

        for idx, (cam, img) in enumerate(zip(cameras, images)):
            filename = f"frame_{idx:05d}.png"
            rel_path = f"images/{filename}"

            if copy_images:
                self._save_image(img, images_dir / filename)

            # Extract intrinsics from CameraParameters
            K = cam.get_intrinsics()  # 3x3
            fl_x = float(K[0, 0])
            fl_y = float(K[1, 1])
            cx = float(K[0, 2])
            cy = float(K[1, 2])

            # camera-to-world (c2w)
            c2w = cam.get_view_matrix()  # 4x4

            frame = NerfstudioFrame(
                file_path=rel_path,
                transform_matrix=c2w,
                fl_x=fl_x,
                fl_y=fl_y,
                cx=cx,
                cy=cy,
                w=cam.width,
                h=cam.height,
            )
            self.frames.append(frame)

        return self._write_transforms()

    def from_existing_transforms(
        self,
        transforms_path: Union[str, Path],
        images_dir: Union[str, Path],
        image_width: int = 800,
        image_height: int = 800,
    ) -> Path:
        """
        Convert an existing GSplat-style transforms.json to nerfstudio format.

        The GSplat format stores camera_angle_x globally and per-frame
        transform_matrix. nerfstudio wants per-frame fl_x, fl_y, cx, cy.

        Args:
            transforms_path: Path to existing transforms.json
            images_dir: Directory containing training images
            image_width:  Image width (pixels)
            image_height: Image height (pixels)

        Returns:
            Path to the converted transforms.json
        """
        transforms_path = Path(transforms_path)
        images_dir = Path(images_dir)

        with open(transforms_path, "r") as f:
            data = json.load(f)

        # Extract global FOV → focal length
        camera_angle_x = data.get("camera_angle_x", np.radians(50.0))
        fl_x = (image_width / 2.0) / np.tan(camera_angle_x / 2.0)
        fl_y = fl_x  # square pixels
        cx = image_width / 2.0
        cy = image_height / 2.0

        # Copy images to output
        ns_images_dir = self.output_dir / "images"
        ns_images_dir.mkdir(parents=True, exist_ok=True)

        self.frames = []

        for idx, frame_data in enumerate(data.get("frames", [])):
            # Resolve image path
            orig_path = frame_data.get("file_path", f"view_{idx:04d}")
            orig_file = images_dir / (Path(orig_path).stem + ".png")

            # fallback: try with the path directly
            if not orig_file.exists():
                orig_file = images_dir / Path(orig_path).name
            if not orig_file.exists():
                # try numbered pattern
                for candidate in images_dir.glob(f"*{idx:04d}*"):
                    orig_file = candidate
                    break

            filename = f"frame_{idx:05d}.png"
            dest_file = ns_images_dir / filename

            if orig_file.exists() and not dest_file.exists():
                shutil.copy2(str(orig_file), str(dest_file))

            c2w = np.array(frame_data["transform_matrix"], dtype=np.float32)
            # Ensure 4x4
            if c2w.shape == (3, 4):
                bottom = np.array([[0, 0, 0, 1]], dtype=np.float32)
                c2w = np.vstack([c2w, bottom])

            frame = NerfstudioFrame(
                file_path=f"images/{filename}",
                transform_matrix=c2w,
                fl_x=fl_x,
                fl_y=fl_y,
                cx=cx,
                cy=cy,
                w=image_width,
                h=image_height,
            )
            self.frames.append(frame)

        return self._write_transforms()

    def add_train_val_split(
        self,
        val_ratio: float = 0.1,
        seed: int = 42,
    ) -> Tuple[Path, Path]:
        """
        Create separate train/val transforms.json files.

        nerfstudio can use train_filenames / val_filenames in
        the transforms, or separate files. We write separate files.

        Args:
            val_ratio: Fraction of frames for validation
            seed: Random seed for reproducibility

        Returns:
            (train_transforms_path, val_transforms_path)
        """
        rng = np.random.default_rng(seed)
        indices = np.arange(len(self.frames))
        rng.shuffle(indices)

        n_val = max(1, int(len(self.frames) * val_ratio))
        val_indices = set(indices[:n_val].tolist())

        train_frames = []
        val_frames = []

        for i, frame in enumerate(self.frames):
            if i in val_indices:
                val_frames.append(frame)
            else:
                train_frames.append(frame)

        train_path = self._write_transforms_subset(
            train_frames, self.output_dir / "transforms_train.json"
        )
        val_path = self._write_transforms_subset(
            val_frames, self.output_dir / "transforms_val.json"
        )

        return train_path, val_path

    def get_scene_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate scene bounding box from camera positions.

        Returns:
            (min_corner, max_corner) each shape (3,)
        """
        positions = np.array([
            f.transform_matrix[:3, 3] for f in self.frames
        ])
        # Scene center ≈ average look-at target (origin in most setups)
        center = positions.mean(axis=0)
        extent = np.linalg.norm(positions - center, axis=1).max()

        return center - extent, center + extent

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _write_transforms(self) -> Path:
        """Write full transforms.json."""
        return self._write_transforms_subset(
            self.frames, self.output_dir / "transforms.json"
        )

    def _write_transforms_subset(
        self, frames: List[NerfstudioFrame], path: Path
    ) -> Path:
        """Write a transforms.json from a frame subset."""
        data = {
            "camera_model": "OPENCV",
            "orientation_override": "none",
            "frames": [f.to_dict() for f in frames],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

    @staticmethod
    def _save_image(image: np.ndarray, path: Path) -> None:
        """Save an image array to disk."""
        try:
            import imageio
            imageio.imwrite(str(path), image)
        except ImportError:
            from PIL import Image
            Image.fromarray(image).save(str(path))


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 4:
        transforms = sys.argv[1]
        images = sys.argv[2]
        output = sys.argv[3]

        adapter = NerfDatasetAdapter(output)
        result = adapter.from_existing_transforms(transforms, images)
        print(f"Wrote nerfstudio dataset → {result}")
    else:
        print("Usage: python nerfstudio_adapter.py <transforms.json> <images_dir> <output_dir>")
