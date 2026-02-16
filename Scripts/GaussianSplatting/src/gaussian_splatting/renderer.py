"""
Gaussian Splatting Renderer Module

Provides rendering capabilities for trained Gaussian Splatting models.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


class GaussianRenderer:
    """
    Renderer for 3D Gaussian Splatting.
    
    Renders trained Gaussian models from arbitrary viewpoints.
    
    Attributes:
        device: Torch device for rendering
        background_color: Background color for rendering
    """
    
    def __init__(
        self,
        device: str = "cuda",
        background_color: Tuple[float, float, float] = (0, 0, 0)
    ):
        self.device = device
        self.background_color = background_color
        self.gaussians = None
    
    def load_model(self, model_path: Union[str, Path]):
        """
        Load trained Gaussian model.
        
        Args:
            model_path: Path to checkpoint or PLY file
        """
        import torch
        
        model_path = Path(model_path)
        
        if model_path.suffix == '.pt':
            # Load checkpoint
            checkpoint = torch.load(str(model_path), map_location=self.device)
            self.gaussians = {
                'means': torch.from_numpy(checkpoint['means']).float().to(self.device),
                'scales': torch.from_numpy(checkpoint['scales']).float().to(self.device),
                'rotations': torch.from_numpy(checkpoint['rotations']).float().to(self.device),
                'opacities': torch.from_numpy(checkpoint['opacities']).float().to(self.device),
                'features_dc': torch.from_numpy(checkpoint['features_dc']).float().to(self.device),
                'features_rest': torch.from_numpy(checkpoint['features_rest']).float().to(self.device),
            }
        elif model_path.suffix == '.ply':
            # Load from PLY
            self._load_from_ply(model_path)
        elif model_path.suffix == '.npz':
            # Load from numpy file
            data = np.load(str(model_path))
            self.gaussians = {
                'means': torch.from_numpy(data['positions']).float().to(self.device),
                'scales': torch.from_numpy(data['scales']).float().to(self.device),
                'rotations': torch.from_numpy(data['rotations']).float().to(self.device),
                'opacities': torch.from_numpy(data['opacities']).float().to(self.device),
                'features_dc': torch.from_numpy(data['features_dc']).float().to(self.device),
                'features_rest': torch.from_numpy(data['features_rest']).float().to(self.device),
            }
        else:
            raise ValueError(f"Unknown model format: {model_path.suffix}")
        
        print(f"Loaded {len(self.gaussians['means'])} Gaussians from {model_path}")
    
    def _load_from_ply(self, ply_path: Path):
        """Load Gaussian parameters from PLY file."""
        import torch
        from plyfile import PlyData
        
        ply_data = PlyData.read(str(ply_path))
        vertex = ply_data['vertex']
        
        n = len(vertex['x'])
        
        # Positions
        positions = np.vstack([vertex['x'], vertex['y'], vertex['z']]).T
        
        # Scales
        scales = np.vstack([
            vertex['scale_0'], vertex['scale_1'], vertex['scale_2']
        ]).T
        
        # Rotations
        rotations = np.vstack([
            vertex['rot_0'], vertex['rot_1'], vertex['rot_2'], vertex['rot_3']
        ]).T
        
        # Opacities
        opacities = np.array(vertex['opacity'])
        
        # SH features
        features_dc = np.vstack([
            vertex['f_dc_0'], vertex['f_dc_1'], vertex['f_dc_2']
        ]).T
        
        # Count SH rest features
        sh_rest_names = [name for name in vertex.dtype.names if name.startswith('f_rest_')]
        num_sh_rest = len(sh_rest_names)
        
        if num_sh_rest > 0:
            features_rest = np.zeros((n, num_sh_rest // 3, 3))
            for i in range(num_sh_rest):
                sh_idx = i // 3
                color_idx = i % 3
                features_rest[:, sh_idx, color_idx] = vertex[f'f_rest_{i}']
        else:
            features_rest = np.zeros((n, 15, 3))
        
        self.gaussians = {
            'means': torch.from_numpy(positions).float().to(self.device),
            'scales': torch.from_numpy(scales).float().to(self.device),
            'rotations': torch.from_numpy(rotations).float().to(self.device),
            'opacities': torch.from_numpy(opacities).float().to(self.device),
            'features_dc': torch.from_numpy(features_dc).float().to(self.device),
            'features_rest': torch.from_numpy(features_rest).float().to(self.device),
        }
    
    def render(
        self,
        camera,
        width: Optional[int] = None,
        height: Optional[int] = None
    ) -> np.ndarray:
        """
        Render Gaussians from camera viewpoint.
        
        Args:
            camera: CameraParameters or dictionary with camera info
            width: Override image width
            height: Override image height
            
        Returns:
            Rendered image as numpy array (H, W, 3)
        """
        import torch
        from torch.nn import functional as F
        
        if self.gaussians is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        
        # Get camera parameters
        if hasattr(camera, 'get_view_matrix'):
            viewmat = torch.from_numpy(camera.get_view_matrix()).float().to(self.device)
            K = torch.from_numpy(camera.get_intrinsics()).float().to(self.device)
            w = width or camera.width
            h = height or camera.height
            near = camera.near
            far = camera.far
        else:
            viewmat = torch.from_numpy(np.array(camera['extrinsics'])).float().to(self.device)
            K = torch.from_numpy(np.array(camera['intrinsics'])).float().to(self.device)
            w = width or camera['width']
            h = height or camera['height']
            near = camera.get('near', 0.01)
            far = camera.get('far', 100.0)
        
        try:
            # Use gsplat for rendering
            from gsplat import rasterization
            
            # Prepare parameters
            means = self.gaussians['means']
            scales = torch.exp(self.gaussians['scales'])
            quats = F.normalize(self.gaussians['rotations'], dim=-1)
            opacities = torch.sigmoid(self.gaussians['opacities'])
            
            # Colors from SH
            C0 = 0.28209479177387814
            colors = self.gaussians['features_dc'] * C0
            colors = torch.sigmoid(colors)
            
            # Rasterize
            rendered, _, _ = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmat.unsqueeze(0),
                Ks=K.unsqueeze(0),
                width=w,
                height=h,
                near_plane=near,
                far_plane=far,
            )
            
            image = rendered.squeeze(0).permute(1, 2, 0)
            
        except ImportError:
            # Fallback rendering
            image = self._render_simple(viewmat, K, w, h)
        
        # Convert to numpy
        image = image.clamp(0, 1).cpu().numpy()
        image = (image * 255).astype(np.uint8)
        
        return image
    
    def _render_simple(self, viewmat, K, width, height):
        """Simple fallback rendering."""
        import torch
        
        means = self.gaussians['means']
        
        # Project to camera
        points_homo = torch.cat([
            means,
            torch.ones(len(means), 1, device=self.device)
        ], dim=-1)
        
        cam_points = points_homo @ torch.inverse(viewmat).T
        cam_points = cam_points[:, :3]
        
        # Project to image
        proj = cam_points @ K.T
        uv = proj[:, :2] / (proj[:, 2:3] + 1e-6)
        
        # Get colors and opacities
        C0 = 0.28209479177387814
        colors = torch.sigmoid(self.gaussians['features_dc'] * C0)
        opacities = torch.sigmoid(self.gaussians['opacities'])
        
        # Simple splatting
        image = torch.zeros(height, width, 3, device=self.device)
        weight = torch.zeros(height, width, 1, device=self.device)
        
        u = uv[:, 0].long()
        v = uv[:, 1].long()
        depth = cam_points[:, 2]
        valid = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (depth > 0)
        
        # Sort by depth (back to front)
        order = torch.argsort(depth, descending=True)
        
        for i in order:
            if valid[i]:
                alpha = opacities[i]
                image[v[i], u[i]] = image[v[i], u[i]] * (1 - alpha) + colors[i] * alpha
        
        return image
    
    def render_orbit(
        self,
        center: np.ndarray,
        radius: float,
        num_frames: int = 120,
        elevation: float = 30.0,
        image_size: Tuple[int, int] = (800, 800)
    ) -> List[np.ndarray]:
        """
        Render orbit animation around object.
        
        Args:
            center: Object center
            radius: Orbit radius
            num_frames: Number of frames
            elevation: Camera elevation angle in degrees
            image_size: Output image size
            
        Returns:
            List of rendered frames
        """
        from .view_generator import CameraParameters
        
        frames = []
        up = np.array([0, 1, 0])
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
                up=up.astype(np.float32),
                fov=50.0,
                width=image_size[0],
                height=image_size[1]
            )
            
            frame = self.render(camera)
            frames.append(frame)
        
        return frames


def render_view(
    model_path: Union[str, Path],
    camera,
    output_path: Optional[Union[str, Path]] = None
) -> np.ndarray:
    """
    Convenience function for single view rendering.
    
    Args:
        model_path: Path to Gaussian model
        camera: Camera parameters
        output_path: Optional output image path
        
    Returns:
        Rendered image
    """
    renderer = GaussianRenderer()
    renderer.load_model(model_path)
    
    image = renderer.render(camera)
    
    if output_path is not None:
        import imageio
        imageio.imwrite(str(output_path), image)
    
    return image


def render_video(
    model_path: Union[str, Path],
    output_path: Union[str, Path],
    center: np.ndarray,
    radius: float,
    num_frames: int = 120,
    fps: int = 30
) -> Path:
    """
    Render orbit video of Gaussian model.
    
    Args:
        model_path: Path to Gaussian model
        output_path: Output video path
        center: Object center
        radius: Orbit radius
        num_frames: Number of frames
        fps: Frames per second
        
    Returns:
        Path to output video
    """
    import imageio
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    renderer = GaussianRenderer()
    renderer.load_model(model_path)
    
    print(f"Rendering {num_frames} frames...")
    frames = renderer.render_orbit(
        center=center,
        radius=radius,
        num_frames=num_frames
    )
    
    print(f"Saving video to {output_path}...")
    imageio.mimwrite(str(output_path), frames, fps=fps)
    
    return output_path


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        model_path = sys.argv[1]
        output_path = sys.argv[2]
        
        print(f"Loading model from {model_path}...")
        renderer = GaussianRenderer()
        renderer.load_model(model_path)
        
        # Get model center and radius
        means = renderer.gaussians['means'].cpu().numpy()
        center = means.mean(axis=0)
        radius = np.linalg.norm(means.max(axis=0) - means.min(axis=0)) * 0.8
        
        if output_path.endswith('.mp4') or output_path.endswith('.gif'):
            print("Rendering video...")
            render_video(model_path, output_path, center, radius)
        else:
            print("Rendering single view...")
            from .view_generator import CameraParameters
            
            camera = CameraParameters(
                position=(center + np.array([radius, radius/2, radius])).astype(np.float32),
                target=center.astype(np.float32),
                up=np.array([0, 1, 0], dtype=np.float32),
                fov=50.0,
                width=800,
                height=800
            )
            render_view(model_path, camera, output_path)
        
        print("Done!")
    else:
        print("Usage: python renderer.py <model.ply/pt> <output.png/mp4>")
