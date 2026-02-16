"""
Interactive Viewer Module

Provides interactive 3D viewing capabilities.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


class InteractiveViewer:
    """
    Interactive 3D Viewer for Pipeline Results.
    
    Provides a unified interface for viewing volumes, meshes,
    and Gaussian Splatting results interactively.
    
    Attributes:
        data: Loaded data for visualization
        plotter: PyVista plotter instance
    """
    
    def __init__(
        self,
        window_size: Tuple[int, int] = (1400, 900),
        background_color: Tuple[float, float, float] = (0.1, 0.1, 0.15)
    ):
        self.window_size = window_size
        self.background_color = background_color
        self.data = {}
        self.plotter = None
    
    def load_volume(
        self,
        path: Union[str, Path],
        name: str = "volume"
    ):
        """Load volume data."""
        import nibabel as nib
        
        path = Path(path)
        nii = nib.load(str(path))
        
        self.data[name] = {
            'type': 'volume',
            'data': nii.get_fdata(),
            'affine': nii.affine,
            'spacing': tuple(abs(nii.affine[i, i]) for i in range(3)),
        }
        
        print(f"Loaded volume: {path.name}")
    
    def load_mesh(
        self,
        path: Union[str, Path],
        name: str = "mesh"
    ):
        """Load mesh data."""
        import trimesh
        
        path = Path(path)
        mesh = trimesh.load(str(path))
        
        self.data[name] = {
            'type': 'mesh',
            'data': mesh,
        }
        
        print(f"Loaded mesh: {path.name} ({len(mesh.vertices)} vertices)")
    
    def load_gaussians(
        self,
        path: Union[str, Path],
        name: str = "gaussians"
    ):
        """Load Gaussian model."""
        from ..gaussian_splatting.renderer import GaussianRenderer
        
        renderer = GaussianRenderer()
        renderer.load_model(path)
        
        self.data[name] = {
            'type': 'gaussians',
            'renderer': renderer,
            'gaussians': renderer.gaussians,
        }
        
        print(f"Loaded Gaussians: {path}")
    
    def show_volume(
        self,
        name: str = "volume",
        threshold: float = 0.3,
        opacity: str = "sigmoid"
    ):
        """Show volume rendering."""
        import pyvista as pv
        
        if name not in self.data:
            raise ValueError(f"Volume '{name}' not loaded")
        
        vol_data = self.data[name]
        volume = vol_data['data']
        spacing = vol_data['spacing']
        
        # Create grid
        grid = pv.ImageData(
            dimensions=np.array(volume.shape) + 1,
            spacing=spacing
        )
        
        # Normalize volume
        vol_norm = (volume - volume.min()) / (volume.max() - volume.min() + 1e-10)
        grid.cell_data['values'] = vol_norm.flatten(order='F')
        
        # Show
        self.plotter = pv.Plotter(window_size=self.window_size)
        self.plotter.set_background(self.background_color)
        self.plotter.add_volume(
            grid,
            scalars='values',
            cmap='bone',
            opacity=opacity,
        )
        self.plotter.show_axes()
        self.plotter.show()
    
    def show_meshes(
        self,
        names: Optional[List[str]] = None,
        colors: Optional[Dict[str, Tuple[float, float, float]]] = None
    ):
        """Show mesh rendering."""
        import pyvista as pv
        
        if names is None:
            names = [n for n, d in self.data.items() if d['type'] == 'mesh']
        
        self.plotter = pv.Plotter(window_size=self.window_size)
        self.plotter.set_background(self.background_color)
        
        for name in names:
            if name not in self.data or self.data[name]['type'] != 'mesh':
                continue
            
            mesh = self.data[name]['data']
            pv_mesh = pv.wrap(mesh)
            
            color = colors.get(name) if colors else None
            self.plotter.add_mesh(pv_mesh, color=color or 'white', name=name)
        
        self.plotter.enable_eye_dome_lighting()
        self.plotter.show_axes()
        self.plotter.show()
    
    def show_gaussians(
        self,
        name: str = "gaussians",
        mode: str = "points"
    ):
        """Show Gaussian splatting."""
        if name not in self.data:
            raise ValueError(f"Gaussians '{name}' not loaded")
        
        from .splat_viewer import SplatViewer
        
        gs_data = self.data[name]
        
        viewer = SplatViewer()
        viewer.gaussians = gs_data['gaussians']
        viewer.renderer = gs_data['renderer']
        
        if mode == "points":
            viewer.show_gaussians_as_points()
        else:
            viewer.show_rendered_view()
    
    def show_comparison(
        self,
        mesh_name: str = "mesh",
        gaussians_name: str = "gaussians",
        output_path: Optional[Union[str, Path]] = None
    ):
        """Show side-by-side comparison."""
        import matplotlib.pyplot as plt
        import pyvista as pv
        from ..gaussian_splatting.view_generator import CameraParameters
        
        if mesh_name not in self.data or gaussians_name not in self.data:
            raise ValueError("Both mesh and gaussians must be loaded")
        
        mesh = self.data[mesh_name]['data']
        gs = self.data[gaussians_name]
        
        # Get common view
        center = np.array(mesh.centroid)
        radius = np.linalg.norm(mesh.extents) * 0.8
        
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
        plotter.set_background(self.background_color)
        plotter.add_mesh(pv.wrap(mesh), color='white')
        plotter.camera_position = [
            camera.position.tolist(),
            camera.target.tolist(),
            camera.up.tolist()
        ]
        mesh_img = plotter.screenshot(return_img=True)
        plotter.close()
        
        # Render Gaussians
        gs_img = gs['renderer'].render(camera)
        
        # Create comparison figure
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        
        axes[0].imshow(mesh_img)
        axes[0].set_title('Mesh Rendering')
        axes[0].axis('off')
        
        axes[1].imshow(gs_img)
        axes[1].set_title('Gaussian Splatting')
        axes[1].axis('off')
        
        plt.tight_layout()
        
        if output_path is not None:
            fig.savefig(str(output_path), dpi=150, bbox_inches='tight')
        
        plt.show()
    
    def create_panel_view(
        self,
        show_volume: bool = True,
        show_mesh: bool = True,
        show_gaussians: bool = True,
        output_path: Optional[Union[str, Path]] = None
    ):
        """Create multi-panel view of all data."""
        import matplotlib.pyplot as plt
        
        panels = []
        titles = []
        
        # Volume slice
        if show_volume:
            for name, data in self.data.items():
                if data['type'] == 'volume':
                    vol = data['data']
                    mid_idx = vol.shape[0] // 2
                    slice_data = vol[mid_idx, :, :]
                    slice_norm = (slice_data - slice_data.min()) / \
                                 (slice_data.max() - slice_data.min() + 1e-10)
                    panels.append(('slice', slice_norm))
                    titles.append(f"Volume: {name}")
                    break
        
        # Mesh rendering
        if show_mesh:
            import pyvista as pv
            
            for name, data in self.data.items():
                if data['type'] == 'mesh':
                    mesh = data['data']
                    
                    plotter = pv.Plotter(off_screen=True, window_size=(600, 600))
                    plotter.set_background(self.background_color)
                    plotter.add_mesh(pv.wrap(mesh), color='white')
                    plotter.camera_position = 'iso'
                    img = plotter.screenshot(return_img=True)
                    plotter.close()
                    
                    panels.append(('image', img))
                    titles.append(f"Mesh: {name}")
                    break
        
        # Gaussian rendering
        if show_gaussians:
            for name, data in self.data.items():
                if data['type'] == 'gaussians':
                    means = data['gaussians']['means'].cpu().numpy()
                    center = means.mean(axis=0)
                    radius = np.linalg.norm(means.max(axis=0) - means.min(axis=0)) * 0.8
                    
                    from ..gaussian_splatting.view_generator import CameraParameters
                    camera = CameraParameters(
                        position=(center + np.array([radius, radius/2, radius])).astype(np.float32),
                        target=center.astype(np.float32),
                        up=np.array([0, 1, 0], dtype=np.float32),
                        fov=50.0,
                        width=600,
                        height=600
                    )
                    
                    img = data['renderer'].render(camera)
                    panels.append(('image', img))
                    titles.append(f"Gaussians: {name}")
                    break
        
        # Create figure
        num_panels = len(panels)
        if num_panels == 0:
            print("No data to display")
            return
        
        fig, axes = plt.subplots(1, num_panels, figsize=(6 * num_panels, 6))
        if num_panels == 1:
            axes = [axes]
        
        for ax, (panel_type, data), title in zip(axes, panels, titles):
            if panel_type == 'slice':
                ax.imshow(data, cmap='bone')
            else:
                ax.imshow(data)
            ax.set_title(title)
            ax.axis('off')
        
        plt.tight_layout()
        
        if output_path is not None:
            fig.savefig(str(output_path), dpi=150, bbox_inches='tight')
        
        plt.show()


def launch_viewer(
    volume_path: Optional[Union[str, Path]] = None,
    mesh_path: Optional[Union[str, Path]] = None,
    gaussians_path: Optional[Union[str, Path]] = None
):
    """
    Launch interactive viewer with loaded data.
    
    Args:
        volume_path: Optional path to volume
        mesh_path: Optional path to mesh
        gaussians_path: Optional path to Gaussians
    """
    viewer = InteractiveViewer()
    
    if volume_path is not None:
        viewer.load_volume(volume_path)
    
    if mesh_path is not None:
        viewer.load_mesh(mesh_path)
    
    if gaussians_path is not None:
        viewer.load_gaussians(gaussians_path)
    
    # Show panel view
    viewer.create_panel_view()
    
    return viewer


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 2:
        # Parse arguments
        args = sys.argv[1:]
        
        volume_path = None
        mesh_path = None
        gaussians_path = None
        
        for arg in args:
            if arg.endswith('.nii') or arg.endswith('.nii.gz'):
                volume_path = arg
            elif arg.endswith('.ply') or arg.endswith('.obj'):
                # Check if it's a mesh or Gaussians
                if 'gaussian' in arg.lower() or 'splat' in arg.lower():
                    gaussians_path = arg
                else:
                    mesh_path = arg
            elif arg.endswith('.pt') or arg.endswith('.npz'):
                gaussians_path = arg
        
        launch_viewer(volume_path, mesh_path, gaussians_path)
    else:
        print("Usage: python interactive.py [volume.nii.gz] [mesh.ply] [gaussians.ply]")
