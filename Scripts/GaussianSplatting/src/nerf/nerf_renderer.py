"""
NeRF Renderer Module

Renders trained NeRF / OpenNeRF models from arbitrary camera viewpoints.
Provides the same interface as GaussianRenderer so both rendering backends
can be used interchangeably in the pipeline.

Two rendering paths:
  1. **nerfstudio API (in-process)** — loads the checkpoint, builds the
     pipeline, and calls model.get_outputs_for_camera() directly.
  2. **ns-render CLI (subprocess)** — launches ``ns-render`` for batch
     rendering of camera paths (orbits, interpolations, etc.).
"""

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


class NerfRenderer:
    """
    Renderer for trained nerfstudio NeRF / OpenNeRF models.

    Mirrors the GaussianRenderer interface:
        renderer = NerfRenderer()
        renderer.load_model(model_dir_or_config)
        image = renderer.render(camera_params)

    Attributes:
        model_dir:   Directory containing nerfstudio outputs
        config_path: Path to config.yml
        device:      torch device string
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model_dir: Optional[Path] = None
        self.config_path: Optional[Path] = None
        self._pipeline = None  # nerfstudio Pipeline (lazy loaded)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self, path: Union[str, Path]) -> None:
        """
        Load a trained nerfstudio model.

        ``path`` can be:
          - A directory containing nerfstudio outputs (searches for config.yml)
          - A direct path to config.yml

        Args:
            path: Model directory or config.yml path
        """
        path = Path(path)

        if path.is_file() and path.name == "config.yml":
            self.config_path = path
            self.model_dir = path.parent
        elif path.is_dir():
            # Search for config.yml
            configs = sorted(path.rglob("config.yml"), reverse=True)
            if not configs:
                raise FileNotFoundError(
                    f"No config.yml found in {path}. "
                    "Was a nerfstudio model trained here?"
                )
            self.config_path = configs[0]
            self.model_dir = self.config_path.parent
        else:
            raise FileNotFoundError(f"Path does not exist: {path}")

        print(f"NeRF model loaded from {self.config_path}")

        # Try pre-loading the pipeline for fast rendering
        try:
            self._load_pipeline()
        except (ImportError, Exception) as exc:
            print(f"  (Pipeline pre-load skipped: {exc})")
            self._pipeline = None

    def _load_pipeline(self) -> None:
        """Load the nerfstudio pipeline into memory."""
        import torch
        from nerfstudio.utils.eval_utils import eval_setup

        _, pipeline, _, _ = eval_setup(
            self.config_path,
            eval_num_rays_per_chunk=1 << 15,
            test_mode="inference",
        )
        pipeline.eval()
        pipeline = pipeline.to(self.device)
        self._pipeline = pipeline
        print(f"  Pipeline loaded on {self.device}")

    # ------------------------------------------------------------------
    # Single-view rendering
    # ------------------------------------------------------------------

    def render(
        self,
        camera,
        render_features: bool = False,
    ) -> np.ndarray:
        """
        Render a single view from a CameraParameters object.

        Falls back to a CLI-based render if the pipeline is not loaded.

        Args:
            camera: CameraParameters (from view_generator)
            render_features: If True and model supports OpenNeRF features,
                             return the feature map alongside the RGB image.

        Returns:
            Rendered RGB image (H, W, 3) uint8.
            If render_features=True, returns a dict with 'rgb' and 'features'.
        """
        if self._pipeline is not None:
            return self._render_api(camera, render_features)
        else:
            return self._render_cli_single(camera)

    def _render_api(
        self, camera, render_features: bool = False
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """Render via nerfstudio Python API."""
        import torch
        from nerfstudio.cameras.cameras import Cameras, CameraType

        K = camera.get_intrinsics()
        c2w = camera.get_view_matrix()

        c2w_tensor = torch.tensor(c2w[:3, :4], dtype=torch.float32).unsqueeze(0)

        ns_camera = Cameras(
            camera_to_worlds=c2w_tensor,
            fx=torch.tensor([K[0, 0]]),
            fy=torch.tensor([K[1, 1]]),
            cx=torch.tensor([K[0, 2]]),
            cy=torch.tensor([K[1, 2]]),
            width=torch.tensor([camera.width]),
            height=torch.tensor([camera.height]),
            camera_type=CameraType.PERSPECTIVE,
        ).to(self.device)

        with torch.no_grad():
            ray_bundle = ns_camera.generate_rays(camera_indices=0)
            outputs = self._pipeline.model.get_outputs(ray_bundle)

        rgb = outputs["rgb"].cpu().numpy()
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

        if render_features and "feature" in outputs:
            features = outputs["feature"].cpu().numpy()
            return {"rgb": rgb, "features": features}

        return rgb

    def _render_cli_single(self, camera) -> np.ndarray:
        """Render a single frame by writing a temp camera JSON and calling ns-render."""
        import tempfile

        K = camera.get_intrinsics()
        c2w = camera.get_view_matrix()

        camera_path_data = {
            "camera_type": "perspective",
            "render_height": camera.height,
            "render_width": camera.width,
            "camera_path": [
                {
                    "camera_to_world": c2w.flatten().tolist(),
                    "fov": camera.fov,
                    "aspect": camera.width / camera.height,
                    "fl_x": float(K[0, 0]),
                    "fl_y": float(K[1, 1]),
                    "cx": float(K[0, 2]),
                    "cy": float(K[1, 2]),
                }
            ],
            "seconds": 0.0,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            cam_path = Path(tmpdir) / "camera_path.json"
            out_dir = Path(tmpdir) / "renders"

            with open(cam_path, "w") as f:
                json.dump(camera_path_data, f, indent=2)

            cmd = [
                "ns-render", "camera-path",
                "--load-config", str(self.config_path),
                "--camera-path-filename", str(cam_path),
                "--output-path", str(out_dir),
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ns-render failed: {result.stderr}")

            # Load the rendered image
            rendered = sorted(out_dir.glob("*.png"))
            if not rendered:
                rendered = sorted(out_dir.rglob("*.png"))

            if rendered:
                import imageio
                return imageio.imread(str(rendered[0]))
            else:
                raise FileNotFoundError(
                    f"No rendered images found in {out_dir}"
                )

    # ------------------------------------------------------------------
    # Multi-view / orbit rendering
    # ------------------------------------------------------------------

    def render_orbit(
        self,
        center: np.ndarray,
        radius: float,
        num_frames: int = 120,
        elevation: float = 30.0,
        image_size: Tuple[int, int] = (800, 800),
    ) -> List[np.ndarray]:
        """
        Render orbit animation around an object.

        Mirrors GaussianRenderer.render_orbit() interface.

        Args:
            center:     Object center (3,)
            radius:     Orbit radius
            num_frames: Number of frames
            elevation:  Camera elevation in degrees
            image_size: (width, height)

        Returns:
            List of rendered frames (H, W, 3) uint8
        """
        from ..gaussian_splatting.view_generator import CameraParameters

        frames = []
        up = np.array([0, 1, 0], dtype=np.float32)
        elev_rad = np.radians(elevation)

        for i in range(num_frames):
            azim_rad = 2 * np.pi * i / num_frames
            x = radius * np.cos(elev_rad) * np.cos(azim_rad)
            y = radius * np.sin(elev_rad)
            z = radius * np.cos(elev_rad) * np.sin(azim_rad)
            position = center + np.array([x, y, z])

            camera = CameraParameters(
                position=position.astype(np.float32),
                target=center.astype(np.float32),
                up=up,
                fov=50.0,
                width=image_size[0],
                height=image_size[1],
            )
            frame = self.render(camera)
            frames.append(frame)

        return frames

    def render_orbit_video(
        self,
        output_path: Union[str, Path],
        center: np.ndarray,
        radius: float,
        num_frames: int = 120,
        fps: int = 30,
        elevation: float = 30.0,
        image_size: Tuple[int, int] = (800, 800),
    ) -> Path:
        """
        Render and save an orbit video.

        Tries nerfstudio's ns-render for efficiency first,
        falls back to frame-by-frame rendering.

        Args:
            output_path: Output video path (.mp4)
            center:      Object center
            radius:      Orbit radius
            num_frames:  Number of frames
            fps:         Frames per second
            elevation:   Camera elevation
            image_size:  Frame dimensions

        Returns:
            Path to output video
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Try ns-render camera-path for efficiency
        try:
            return self._render_orbit_cli(
                output_path, center, radius, num_frames, fps, elevation, image_size
            )
        except (RuntimeError, FileNotFoundError):
            pass

        # Fallback: render frame by frame
        print(f"Rendering {num_frames} frames...")
        frames = self.render_orbit(
            center, radius, num_frames, elevation, image_size
        )

        import imageio
        print(f"Saving video → {output_path}")
        imageio.mimwrite(str(output_path), frames, fps=fps)
        return output_path

    def _render_orbit_cli(
        self,
        output_path: Path,
        center: np.ndarray,
        radius: float,
        num_frames: int,
        fps: int,
        elevation: float,
        image_size: Tuple[int, int],
    ) -> Path:
        """Render orbit via ns-render camera-path."""
        import tempfile

        from ..gaussian_splatting.view_generator import CameraParameters

        up = np.array([0, 1, 0], dtype=np.float32)
        elev_rad = np.radians(elevation)
        camera_path_entries = []

        for i in range(num_frames):
            azim_rad = 2 * np.pi * i / num_frames
            x = radius * np.cos(elev_rad) * np.cos(azim_rad)
            y = radius * np.sin(elev_rad)
            z = radius * np.cos(elev_rad) * np.sin(azim_rad)
            position = center + np.array([x, y, z])

            cam = CameraParameters(
                position=position.astype(np.float32),
                target=center.astype(np.float32),
                up=up,
                fov=50.0,
                width=image_size[0],
                height=image_size[1],
            )

            K = cam.get_intrinsics()
            c2w = cam.get_view_matrix()

            camera_path_entries.append({
                "camera_to_world": c2w.flatten().tolist(),
                "fov": cam.fov,
                "aspect": cam.width / cam.height,
                "fl_x": float(K[0, 0]),
                "fl_y": float(K[1, 1]),
                "cx": float(K[0, 2]),
                "cy": float(K[1, 2]),
            })

        camera_path_data = {
            "camera_type": "perspective",
            "render_height": image_size[1],
            "render_width": image_size[0],
            "camera_path": camera_path_entries,
            "fps": fps,
            "seconds": num_frames / fps,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            cam_path_file = Path(tmpdir) / "camera_path.json"
            with open(cam_path_file, "w") as f:
                json.dump(camera_path_data, f, indent=2)

            cmd = [
                "ns-render", "camera-path",
                "--load-config", str(self.config_path),
                "--camera-path-filename", str(cam_path_file),
                "--output-path", str(output_path),
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ns-render orbit failed: {result.stderr}")

        return output_path

    # ------------------------------------------------------------------
    # Feature querying (OpenNeRF-specific)
    # ------------------------------------------------------------------

    def query_features(
        self,
        points: np.ndarray,
    ) -> Optional[np.ndarray]:
        """
        Query the learned 3D feature field at given world-space points.

        Only available when an OpenNeRF model is loaded via the API.

        Args:
            points: (N, 3) world-space coordinates

        Returns:
            (N, feature_dim) feature vectors, or None if unavailable
        """
        if self._pipeline is None:
            print("Feature querying requires API mode (pipeline loaded).")
            return None

        import torch

        model = self._pipeline.model

        if not hasattr(model, "field") or not hasattr(model.field, "get_features"):
            print("Model does not expose a feature field (not OpenNeRF?).")
            return None

        pts = torch.tensor(points, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            features = model.field.get_features(pts)

        return features.cpu().numpy()

    def query_text(
        self,
        text_query: str,
        camera,
    ) -> Optional[np.ndarray]:
        """
        Render a relevancy map for a text query (OpenNeRF only).

        Uses the learned CLIP feature field to compute per-pixel
        similarity to the text embedding.

        Args:
            text_query: Natural language query (e.g., "fracture", "C5 vertebra")
            camera:     CameraParameters for the view

        Returns:
            Relevancy map (H, W) float32, or None if unavailable
        """
        if self._pipeline is None:
            print("Text querying requires API mode (pipeline loaded).")
            return None

        try:
            import torch
            import clip

            clip_model, _ = clip.load("ViT-B/32", device=self.device)
            text_tokens = clip.tokenize([text_query]).to(self.device)

            with torch.no_grad():
                text_features = clip_model.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Render feature map
            result = self.render(camera, render_features=True)

            if isinstance(result, dict) and "features" in result:
                feat_map = result["features"]  # (H, W, D)
                feat_flat = feat_map.reshape(-1, feat_map.shape[-1])
                feat_tensor = torch.tensor(
                    feat_flat, dtype=torch.float32, device=self.device
                )
                feat_tensor = feat_tensor / (
                    feat_tensor.norm(dim=-1, keepdim=True) + 1e-6
                )

                similarity = (feat_tensor @ text_features.T).squeeze(-1)
                relevancy = similarity.cpu().numpy().reshape(
                    feat_map.shape[0], feat_map.shape[1]
                )
                return relevancy
            else:
                print("No feature output available from model.")
                return None

        except ImportError:
            print("CLIP not installed. Install with: pip install git+https://github.com/openai/CLIP.git")
            return None


# ======================================================================
# Convenience functions (mirror render_view / render_video from gsplat)
# ======================================================================


def render_nerf_view(
    model_path: Union[str, Path],
    camera,
    output_path: Optional[Union[str, Path]] = None,
    device: str = "cuda",
) -> np.ndarray:
    """
    Render a single NeRF view.

    Args:
        model_path:  Path to nerfstudio model directory or config.yml
        camera:      CameraParameters
        output_path: Optional — save rendered image here
        device:      torch device

    Returns:
        Rendered image (H, W, 3) uint8
    """
    renderer = NerfRenderer(device=device)
    renderer.load_model(model_path)

    image = renderer.render(camera)

    if output_path is not None:
        try:
            import imageio
            imageio.imwrite(str(output_path), image)
        except ImportError:
            from PIL import Image
            Image.fromarray(image).save(str(output_path))

    return image


def render_nerf_video(
    model_path: Union[str, Path],
    output_path: Union[str, Path],
    center: np.ndarray,
    radius: float,
    num_frames: int = 120,
    fps: int = 30,
    device: str = "cuda",
) -> Path:
    """
    Render an orbit video from a trained NeRF model.

    Args:
        model_path:  Path to nerfstudio model directory
        output_path: Output video path (.mp4)
        center:      Object center (3,)
        radius:      Orbit radius
        num_frames:  Number of frames
        fps:         Frames per second
        device:      torch device

    Returns:
        Path to output video
    """
    renderer = NerfRenderer(device=device)
    renderer.load_model(model_path)

    return renderer.render_orbit_video(
        output_path=output_path,
        center=center,
        radius=radius,
        num_frames=num_frames,
        fps=fps,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3:
        model = sys.argv[1]
        output = sys.argv[2]

        renderer = NerfRenderer()
        renderer.load_model(model)

        # Find model center from the dataset
        config_dir = renderer.config_path.parent
        transforms_candidates = list(config_dir.rglob("transforms.json"))
        if transforms_candidates:
            with open(transforms_candidates[0]) as f:
                tdata = json.load(f)
            positions = np.array([
                f["transform_matrix"][:3][3]
                if len(f["transform_matrix"]) == 4
                else [0, 0, 0]
                for f in tdata.get("frames", [])
            ])
            center = positions.mean(axis=0) if len(positions) > 0 else np.zeros(3)
        else:
            center = np.zeros(3)

        radius = 2.0

        if output.endswith(".mp4") or output.endswith(".gif"):
            render_nerf_video(model, output, center, radius)
        else:
            from ..gaussian_splatting.view_generator import CameraParameters

            camera = CameraParameters(
                position=(center + np.array([radius, radius / 2, radius])).astype(np.float32),
                target=center.astype(np.float32),
                up=np.array([0, 1, 0], dtype=np.float32),
                fov=50.0,
                width=800,
                height=800,
            )
            render_nerf_view(model, camera, output)

        print("Done!")
    else:
        print("Usage: python nerf_renderer.py <model_dir_or_config> <output.png/mp4>")
