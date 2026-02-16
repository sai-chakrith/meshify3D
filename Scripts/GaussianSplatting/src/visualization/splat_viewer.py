"""
Splat Viewer Module

Provides visualization tools for Gaussian Splatting results.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


class SplatViewer:
    """
    Gaussian Splatting Viewer.
    
    Provides visualization and comparison of Gaussian
    Splatting results.
    
    Attributes:
        gaussians: Loaded Gaussian parameters
        device: Torch device
    """
    
    def __init__(
        self,
        device: str = "cuda",
        background_color: Tuple[float, float, float] = (0, 0, 0)
    ):
        self.device = device
        self.background_color = background_color
        self.gaussians = None
        self.renderer = None
    
    def load_model(self, model_path: Union[str, Path]):
        """
        Load Gaussian model.
        
        Args:
            model_path: Path to model file
        """
        from ..gaussian_splatting.renderer import GaussianRenderer
        
        self.renderer = GaussianRenderer(
            device=self.device,
            background_color=self.background_color
        )
        self.renderer.load_model(model_path)
        self.gaussians = self.renderer.gaussians
    
    def show_gaussians_as_points(
        self,
        max_points: int = 100000,
        point_size: float = 2.0,
        color_by: str = "color"
    ):
        """
        Visualize Gaussians as point cloud.
        
        Args:
            max_points: Maximum points to display
            point_size: Point size
            color_by: Color mode (color, opacity, scale)
        """
        import pyvista as pv
        
        if self.gaussians is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        
        # Get positions
        means = self.gaussians['means'].cpu().numpy()
        
        # Subsample if needed
        if len(means) > max_points:
            indices = np.random.choice(len(means), max_points, replace=False)
            means = means[indices]
        else:
            indices = np.arange(len(means))
        
        # Create point cloud
        cloud = pv.PolyData(means)
        
        # Add colors based on mode
        if color_by == "color":
            C0 = 0.28209479177387814
            colors = self.gaussians['features_dc'].cpu().numpy()[indices]
            colors = 1 / (1 + np.exp(-colors * C0))  # Sigmoid
            cloud['RGB'] = colors
            
        elif color_by == "opacity":
            opacities = self.gaussians['opacities'].cpu().numpy()[indices]
            opacities = 1 / (1 + np.exp(-opacities))  # Sigmoid
            cloud['opacity'] = opacities
            
        elif color_by == "scale":
            scales = self.gaussians['scales'].cpu().numpy()[indices]
            scales = np.exp(scales).mean(axis=1)
            cloud['scale'] = scales
        
        # Visualize
        plotter = pv.Plotter()
        plotter.set_background(self.background_color)
        
        if color_by == "color":
            plotter.add_points(cloud, scalars='RGB', rgb=True, point_size=point_size)
        else:
            plotter.add_points(cloud, scalars=color_by, point_size=point_size, cmap='viridis')
        
        plotter.show_axes()
        plotter.show()
    
    def show_rendered_view(
        self,
        camera=None,
        image_size: Tuple[int, int] = (800, 800)
    ):
        """
        Show interactive rendered view.
        
        Args:
            camera: Camera parameters
            image_size: Image dimensions
        """
        import matplotlib.pyplot as plt
        from ..gaussian_splatting.view_generator import CameraParameters
        
        if self.renderer is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        
        if camera is None:
            # Create default camera
            means = self.gaussians['means'].cpu().numpy()
            center = means.mean(axis=0)
            radius = np.linalg.norm(means.max(axis=0) - means.min(axis=0)) * 0.8
            
            camera = CameraParameters(
                position=(center + np.array([radius, radius/2, radius])).astype(np.float32),
                target=center.astype(np.float32),
                up=np.array([0, 1, 0], dtype=np.float32),
                fov=50.0,
                width=image_size[0],
                height=image_size[1]
            )
        
        image = self.renderer.render(camera)
        
        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        plt.axis('off')
        plt.title('Gaussian Splatting Render')
        plt.show()
    
    def render_orbit_animation(
        self,
        output_path: Union[str, Path],
        num_frames: int = 120,
        fps: int = 30,
        elevation: float = 30.0,
        image_size: Tuple[int, int] = (800, 800)
    ):
        """
        Render orbit animation.
        
        Args:
            output_path: Output video path
            num_frames: Number of frames
            fps: Frames per second
            elevation: Camera elevation angle
            image_size: Image dimensions
        """
        import imageio
        
        if self.renderer is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Get center and radius
        means = self.gaussians['means'].cpu().numpy()
        center = means.mean(axis=0)
        radius = np.linalg.norm(means.max(axis=0) - means.min(axis=0)) * 0.8
        
        print(f"Rendering {num_frames} frames...")
        frames = self.renderer.render_orbit(
            center=center,
            radius=radius,
            num_frames=num_frames,
            elevation=elevation,
            image_size=image_size
        )
        
        print(f"Saving to {output_path}...")
        if output_path.suffix == '.gif':
            imageio.mimsave(str(output_path), frames, duration=1000/fps)
        else:
            imageio.mimwrite(str(output_path), frames, fps=fps)
        
        print("Done!")
    
    def create_quality_comparison(
        self,
        gt_image: np.ndarray,
        camera,
        output_path: Optional[Union[str, Path]] = None
    ):
        """
        Create side-by-side comparison with ground truth.
        
        Args:
            gt_image: Ground truth image
            camera: Camera parameters for rendering
            output_path: Optional output path
            
        Returns:
            Comparison image
        """
        import matplotlib.pyplot as plt
        
        if self.renderer is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        
        # Render
        rendered = self.renderer.render(camera)
        
        # Compute metrics
        mse = np.mean((gt_image.astype(float) - rendered.astype(float)) ** 2)
        psnr = 10 * np.log10(255**2 / (mse + 1e-10))
        
        # Create comparison figure
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        axes[0].imshow(gt_image)
        axes[0].set_title('Ground Truth')
        axes[0].axis('off')
        
        axes[1].imshow(rendered)
        axes[1].set_title('Rendered')
        axes[1].axis('off')
        
        # Difference image
        diff = np.abs(gt_image.astype(float) - rendered.astype(float))
        diff = (diff / diff.max() * 255).astype(np.uint8)
        axes[2].imshow(diff)
        axes[2].set_title(f'Difference (PSNR: {psnr:.2f} dB)')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if output_path is not None:
            fig.savefig(str(output_path), dpi=150, bbox_inches='tight')
        
        plt.show()
        
        return {
            'psnr': psnr,
            'mse': mse,
            'rendered': rendered,
            'difference': diff,
        }
    
    def get_statistics(self) -> Dict:
        """Get Gaussian model statistics."""
        if self.gaussians is None:
            return {}
        
        means = self.gaussians['means'].cpu().numpy()
        scales = np.exp(self.gaussians['scales'].cpu().numpy())
        opacities = 1 / (1 + np.exp(-self.gaussians['opacities'].cpu().numpy()))
        
        return {
            'num_gaussians': len(means),
            'bounds': {
                'min': means.min(axis=0).tolist(),
                'max': means.max(axis=0).tolist(),
            },
            'centroid': means.mean(axis=0).tolist(),
            'scale_stats': {
                'min': scales.min(),
                'max': scales.max(),
                'mean': scales.mean(),
            },
            'opacity_stats': {
                'min': opacities.min(),
                'max': opacities.max(),
                'mean': opacities.mean(),
            },
        }


def visualize_gaussians(
    model_path: Union[str, Path],
    mode: str = "points"
):
    """
    Convenience function for Gaussian visualization.
    
    Args:
        model_path: Path to model
        mode: Visualization mode (points, render)
    """
    viewer = SplatViewer()
    viewer.load_model(model_path)
    
    if mode == "points":
        viewer.show_gaussians_as_points()
    else:
        viewer.show_rendered_view()


def create_comparison_view(
    model_path: Union[str, Path],
    mesh_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Create comparison between mesh and Gaussian rendering.
    
    Args:
        model_path: Path to Gaussian model
        mesh_path: Path to mesh
        output_path: Optional output path
        
    Returns:
        Comparison metrics
    """
    import matplotlib.pyplot as plt
    import pyvista as pv
    import trimesh
    from ..gaussian_splatting.view_generator import CameraParameters
    
    # Load mesh
    mesh = trimesh.load(str(mesh_path))
    center = mesh.centroid
    radius = np.linalg.norm(mesh.extents) * 0.8
    
    # Create camera
    camera = CameraParameters(
        position=(center + np.array([radius, radius/2, radius])).astype(np.float32),
        target=center.astype(np.float32),
        up=np.array([0, 1, 0], dtype=np.float32),
        fov=50.0,
        width=800,
        height=800
    )
    
    # Render mesh
    plotter = pv.Plotter(off_screen=True, window_size=(800, 800))
    plotter.add_mesh(pv.wrap(mesh), color='white')
    plotter.camera_position = [
        camera.position.tolist(),
        camera.target.tolist(),
        camera.up.tolist()
    ]
    mesh_render = plotter.screenshot(return_img=True)
    plotter.close()
    
    # Render Gaussians
    viewer = SplatViewer()
    viewer.load_model(model_path)
    splat_render = viewer.renderer.render(camera)
    
    # Create comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    
    axes[0].imshow(mesh_render)
    axes[0].set_title('Mesh Rendering')
    axes[0].axis('off')
    
    axes[1].imshow(splat_render)
    axes[1].set_title('Gaussian Splatting')
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if output_path is not None:
        fig.savefig(str(output_path), dpi=150, bbox_inches='tight')
    
    plt.show()
    
    return {
        'mesh_render': mesh_render,
        'splat_render': splat_render,
        'statistics': viewer.get_statistics(),
    }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 2:
        model_path = sys.argv[1]
        mode = sys.argv[2] if len(sys.argv) > 2 else "points"
        
        print(f"Loading {model_path}...")
        visualize_gaussians(model_path, mode)
    else:
        print("Usage: python splat_viewer.py <model.ply> [points|render]")
