"""
View Generator Module

Generates synthetic multi-view images from meshes for Gaussian Splatting training.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


@dataclass
class CameraParameters:
    """Camera parameters for rendering."""
    position: np.ndarray      # (3,) camera position
    target: np.ndarray        # (3,) look-at target
    up: np.ndarray            # (3,) up vector
    fov: float                # Field of view in degrees
    width: int                # Image width
    height: int               # Image height
    near: float = 0.01        # Near clipping plane
    far: float = 100.0        # Far clipping plane
    
    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height
    
    def get_view_matrix(self) -> np.ndarray:
        """Compute view matrix (camera-to-world transform)."""
        forward = self.target - self.position
        forward = forward / (np.linalg.norm(forward) + 1e-10)
        
        right = np.cross(forward, self.up)
        right = right / (np.linalg.norm(right) + 1e-10)
        
        up = np.cross(right, forward)
        
        view = np.eye(4)
        view[:3, 0] = right
        view[:3, 1] = up
        view[:3, 2] = -forward
        view[:3, 3] = self.position
        
        return view.astype(np.float32)
    
    def get_projection_matrix(self) -> np.ndarray:
        """Compute perspective projection matrix."""
        fov_rad = np.radians(self.fov)
        f = 1.0 / np.tan(fov_rad / 2)
        
        proj = np.zeros((4, 4), dtype=np.float32)
        proj[0, 0] = f / self.aspect_ratio
        proj[1, 1] = f
        proj[2, 2] = (self.far + self.near) / (self.near - self.far)
        proj[2, 3] = (2 * self.far * self.near) / (self.near - self.far)
        proj[3, 2] = -1
        
        return proj
    
    def get_intrinsics(self) -> np.ndarray:
        """Get camera intrinsic matrix (3x3)."""
        fov_rad = np.radians(self.fov)
        fx = self.width / (2 * np.tan(fov_rad / 2))
        fy = fx  # Square pixels
        cx = self.width / 2
        cy = self.height / 2
        
        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        return K


class ViewGenerator:
    """
    Multi-View Image Generator.
    
    Renders meshes from multiple viewpoints to create
    training data for Gaussian Splatting.
    
    Attributes:
        image_size: Output image dimensions (width, height)
        num_views: Number of views to generate
        camera_distance: Distance from object center
        fov: Field of view in degrees
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int] = (800, 800),
        num_views: int = 100,
        camera_distance: float = 2.0,
        fov: float = 50.0,
        near: float = 0.01,
        far: float = 100.0,
        background_color: Tuple[float, float, float] = (0, 0, 0)
    ):
        self.image_size = image_size
        self.num_views = num_views
        self.camera_distance = camera_distance
        self.fov = fov
        self.near = near
        self.far = far
        self.background_color = background_color
    
    def generate_cameras_orbit(
        self,
        center: np.ndarray,
        radius: Optional[float] = None,
        elevations: Optional[List[float]] = None,
        num_azimuths: int = 8
    ) -> List[CameraParameters]:
        """
        Generate camera positions on orbital paths.
        
        Args:
            center: Object center
            radius: Orbit radius (auto-computed if None)
            elevations: Elevation angles in degrees
            num_azimuths: Number of azimuth samples per elevation
            
        Returns:
            List of CameraParameters
        """
        if radius is None:
            radius = self.camera_distance
        
        if elevations is None:
            elevations = [-30, 0, 30, 60]
        
        cameras = []
        width, height = self.image_size
        up = np.array([0, 1, 0])
        
        for elev in elevations:
            elev_rad = np.radians(elev)
            
            for i in range(num_azimuths):
                azim_rad = 2 * np.pi * i / num_azimuths
                
                # Compute camera position
                x = radius * np.cos(elev_rad) * np.cos(azim_rad)
                y = radius * np.sin(elev_rad)
                z = radius * np.cos(elev_rad) * np.sin(azim_rad)
                
                position = center + np.array([x, y, z])
                
                cam = CameraParameters(
                    position=position.astype(np.float32),
                    target=center.astype(np.float32),
                    up=up.astype(np.float32),
                    fov=self.fov,
                    width=width,
                    height=height,
                    near=self.near,
                    far=self.far
                )
                cameras.append(cam)
        
        return cameras
    
    def generate_cameras_random(
        self,
        center: np.ndarray,
        radius: Optional[float] = None,
        num_cameras: Optional[int] = None
    ) -> List[CameraParameters]:
        """
        Generate random camera positions on sphere.
        
        Args:
            center: Object center
            radius: Sphere radius
            num_cameras: Number of cameras
            
        Returns:
            List of CameraParameters
        """
        if radius is None:
            radius = self.camera_distance
        
        if num_cameras is None:
            num_cameras = self.num_views
        
        cameras = []
        width, height = self.image_size
        up = np.array([0, 1, 0])
        
        for _ in range(num_cameras):
            # Random point on sphere (uniform distribution)
            theta = 2 * np.pi * np.random.rand()
            phi = np.arccos(2 * np.random.rand() - 1)
            
            x = radius * np.sin(phi) * np.cos(theta)
            y = radius * np.sin(phi) * np.sin(theta)
            z = radius * np.cos(phi)
            
            position = center + np.array([x, y, z])
            
            cam = CameraParameters(
                position=position.astype(np.float32),
                target=center.astype(np.float32),
                up=up.astype(np.float32),
                fov=self.fov,
                width=width,
                height=height,
                near=self.near,
                far=self.far
            )
            cameras.append(cam)
        
        return cameras
    
    def render_views(
        self,
        mesh,
        cameras: List[CameraParameters],
        output_dir: Optional[Union[str, Path]] = None,
        return_images: bool = True
    ) -> List[np.ndarray]:
        """
        Render mesh from multiple camera views.
        
        Args:
            mesh: Input mesh (trimesh or MeshData)
            cameras: List of camera parameters
            output_dir: Directory to save images
            return_images: Whether to return images
            
        Returns:
            List of rendered images (H, W, 3)
        """
        import pyvista as pv
        
        # Convert to PyVista mesh
        if hasattr(mesh, 'to_trimesh'):
            tm = mesh.to_trimesh()
        else:
            tm = mesh
        
        pv_mesh = pv.wrap(tm)
        
        # Compute center and scale
        center = pv_mesh.center
        bounds = pv_mesh.bounds
        scale = max(
            bounds[1] - bounds[0],
            bounds[3] - bounds[2],
            bounds[5] - bounds[4]
        )
        
        images = []
        
        # Set up offscreen rendering
        pv.start_xvfb()  # For headless rendering
        
        for i, cam in enumerate(cameras):
            # Create plotter
            plotter = pv.Plotter(
                off_screen=True,
                window_size=self.image_size
            )
            
            # Add mesh with colors if available
            if hasattr(pv_mesh, 'point_data') and 'RGB' in pv_mesh.point_data:
                plotter.add_mesh(pv_mesh, scalars='RGB', rgb=True)
            else:
                plotter.add_mesh(pv_mesh, color='white')
            
            # Set camera
            plotter.camera_position = [
                cam.position.tolist(),
                cam.target.tolist(),
                cam.up.tolist()
            ]
            plotter.camera.view_angle = cam.fov
            plotter.camera.clipping_range = (cam.near * scale, cam.far * scale)
            
            # Set background
            plotter.set_background(self.background_color)
            
            # Render
            img = plotter.screenshot(return_img=True)
            plotter.close()
            
            # Save if requested
            if output_dir is not None:
                output_dir = Path(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                
                import imageio
                imageio.imwrite(str(output_dir / f"view_{i:04d}.png"), img)
            
            if return_images:
                images.append(img)
        
        return images
    
    def save_camera_data(
        self,
        cameras: List[CameraParameters],
        output_path: Union[str, Path],
        format: str = "json"
    ):
        """
        Save camera parameters to file.
        
        Args:
            cameras: List of camera parameters
            output_path: Output file path
            format: Output format (json, transforms)
        """
        import json
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "transforms":
            # NeRF/Gaussian Splatting transforms.json format
            data = {
                "camera_angle_x": np.radians(cameras[0].fov),
                "frames": []
            }
            
            for i, cam in enumerate(cameras):
                frame = {
                    "file_path": f"./images/view_{i:04d}",
                    "transform_matrix": cam.get_view_matrix().tolist(),
                }
                data["frames"].append(frame)
        else:
            # Simple JSON format
            data = {
                "cameras": [
                    {
                        "position": cam.position.tolist(),
                        "target": cam.target.tolist(),
                        "up": cam.up.tolist(),
                        "fov": cam.fov,
                        "width": cam.width,
                        "height": cam.height,
                        "intrinsics": cam.get_intrinsics().tolist(),
                        "extrinsics": cam.get_view_matrix().tolist(),
                    }
                    for cam in cameras
                ]
            }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)


def render_multi_view(
    mesh,
    output_dir: Union[str, Path],
    num_views: int = 100,
    image_size: Tuple[int, int] = (800, 800)
) -> Path:
    """
    Convenience function for multi-view rendering.
    
    Args:
        mesh: Input mesh
        output_dir: Output directory
        num_views: Number of views
        image_size: Output image size
        
    Returns:
        Path to output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute mesh center and radius
    import trimesh
    if hasattr(mesh, 'to_trimesh'):
        tm = mesh.to_trimesh()
    else:
        tm = mesh
    
    center = tm.centroid
    radius = np.linalg.norm(tm.extents) * 0.8
    
    # Generate views
    generator = ViewGenerator(
        image_size=image_size,
        num_views=num_views,
        camera_distance=radius
    )
    
    # Orbital cameras
    cameras = generator.generate_cameras_orbit(
        center=center,
        radius=radius,
        elevations=[-45, -20, 0, 20, 45, 70],
        num_azimuths=num_views // 6
    )
    
    # Render and save
    images_dir = output_dir / "images"
    generator.render_views(
        mesh,
        cameras,
        output_dir=images_dir,
        return_images=False
    )
    
    # Save camera data
    generator.save_camera_data(
        cameras,
        output_dir / "transforms.json",
        format="transforms"
    )
    
    print(f"Rendered {len(cameras)} views to {images_dir}")
    
    return output_dir


def generate_orbit_views(
    center: np.ndarray,
    radius: float,
    num_views: int = 100,
    image_size: Tuple[int, int] = (800, 800)
) -> List[CameraParameters]:
    """
    Convenience function for orbital view generation.
    
    Args:
        center: Object center
        radius: Orbit radius
        num_views: Number of views
        image_size: Image dimensions
        
    Returns:
        List of CameraParameters
    """
    generator = ViewGenerator(
        image_size=image_size,
        num_views=num_views,
        camera_distance=radius
    )
    
    return generator.generate_cameras_orbit(
        center=center,
        radius=radius,
        num_azimuths=num_views // 4
    )


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        import trimesh
        
        mesh_path = sys.argv[1]
        output_dir = sys.argv[2]
        num_views = int(sys.argv[3]) if len(sys.argv) > 3 else 100
        
        print(f"Loading mesh from {mesh_path}...")
        mesh = trimesh.load(mesh_path)
        
        print(f"Rendering {num_views} views...")
        render_multi_view(mesh, output_dir, num_views)
        
        print("Done!")
    else:
        print("Usage: python view_generator.py <mesh.ply> <output_dir> [num_views]")
