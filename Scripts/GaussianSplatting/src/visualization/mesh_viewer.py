"""
Mesh Viewer Module

Provides visualization tools for 3D meshes.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


# Cervical vertebrae colors
VERTEBRA_COLORS = {
    'C1': (0.8, 0.2, 0.2),   # Red
    'C2': (0.2, 0.8, 0.2),   # Green
    'C3': (0.2, 0.2, 0.8),   # Blue
    'C4': (0.8, 0.8, 0.2),   # Yellow
    'C5': (0.8, 0.2, 0.8),   # Magenta
    'C6': (0.2, 0.8, 0.8),   # Cyan
    'C7': (0.9, 0.5, 0.2),   # Orange
}

# Fracture highlighting colors
FRACTURE_COLORS = {
    'normal': (0.9, 0.9, 0.9),      # Light gray
    'low_risk': (1.0, 1.0, 0.5),    # Yellow
    'medium_risk': (1.0, 0.6, 0.2), # Orange
    'high_risk': (1.0, 0.2, 0.2),   # Red
}


class MeshViewer:
    """
    Mesh Viewer for Vertebrae Visualization.
    
    Provides interactive 3D visualization of vertebrae meshes
    with support for fracture highlighting.
    
    Attributes:
        meshes: Dictionary of mesh name -> mesh data
        background_color: Background color for rendering
    """
    
    def __init__(
        self,
        background_color: Tuple[float, float, float] = (0.1, 0.1, 0.15),
        edge_color: Optional[Tuple[float, float, float]] = None,
        show_edges: bool = False
    ):
        self.meshes = {}
        self.background_color = background_color
        self.edge_color = edge_color
        self.show_edges = show_edges
        self.plotter = None
    
    def add_mesh(
        self,
        name: str,
        mesh,
        color: Optional[Tuple[float, float, float]] = None,
        opacity: float = 1.0,
        scalars: Optional[np.ndarray] = None,
        cmap: str = "viridis"
    ):
        """
        Add mesh to viewer.
        
        Args:
            name: Mesh identifier
            mesh: MeshData, trimesh, or PyVista mesh
            color: RGB color (0-1 range)
            opacity: Mesh opacity
            scalars: Optional scalar values for coloring
            cmap: Colormap for scalars
        """
        self.meshes[name] = {
            'mesh': mesh,
            'color': color,
            'opacity': opacity,
            'scalars': scalars,
            'cmap': cmap,
        }
    
    def add_vertebrae(
        self,
        vertebrae_meshes: Dict[str, any],
        use_colors: bool = True
    ):
        """
        Add vertebrae meshes with default colors.
        
        Args:
            vertebrae_meshes: Dictionary of vertebra name -> mesh
            use_colors: Use preset colors for vertebrae
        """
        for name, mesh in vertebrae_meshes.items():
            color = VERTEBRA_COLORS.get(name) if use_colors else None
            self.add_mesh(name, mesh, color=color)
    
    def show(
        self,
        camera_position: Optional[str] = 'iso',
        window_size: Tuple[int, int] = (1024, 768),
        screenshot: Optional[Union[str, Path]] = None
    ):
        """
        Display meshes interactively.
        
        Args:
            camera_position: Initial camera position
            window_size: Window dimensions
            screenshot: Optional screenshot path
        """
        import pyvista as pv
        
        self.plotter = pv.Plotter(window_size=window_size)
        self.plotter.set_background(self.background_color)
        
        for name, data in self.meshes.items():
            pv_mesh = self._to_pyvista(data['mesh'])
            
            kwargs = {
                'opacity': data['opacity'],
                'show_edges': self.show_edges,
            }
            
            if data['scalars'] is not None:
                kwargs['scalars'] = data['scalars']
                kwargs['cmap'] = data['cmap']
            elif data['color'] is not None:
                kwargs['color'] = data['color']
            
            if self.edge_color is not None:
                kwargs['edge_color'] = self.edge_color
            
            self.plotter.add_mesh(pv_mesh, **kwargs, name=name)
        
        # Add camera light
        self.plotter.enable_eye_dome_lighting()
        
        # Set camera
        if camera_position is not None:
            self.plotter.camera_position = camera_position
        
        # Show axes
        self.plotter.show_axes()
        
        # Take screenshot if requested
        if screenshot is not None:
            self.plotter.show(auto_close=False)
            self.plotter.screenshot(str(screenshot))
            self.plotter.close()
        else:
            self.plotter.show()
        
        return self.plotter
    
    def _to_pyvista(self, mesh):
        """Convert mesh to PyVista format."""
        import pyvista as pv
        
        # If already PyVista
        if isinstance(mesh, pv.DataSet):
            return mesh
        
        # If MeshData
        if hasattr(mesh, 'to_trimesh'):
            tm = mesh.to_trimesh()
            return pv.wrap(tm)
        
        # If trimesh
        if hasattr(mesh, 'vertices') and hasattr(mesh, 'faces'):
            return pv.wrap(mesh)
        
        raise ValueError(f"Unknown mesh type: {type(mesh)}")
    
    def highlight_fractures(
        self,
        fracture_probabilities: Dict[str, float],
        threshold_low: float = 0.3,
        threshold_high: float = 0.7
    ):
        """
        Highlight vertebrae by fracture probability.
        
        Args:
            fracture_probabilities: Dict of vertebra name -> probability
            threshold_low: Low risk threshold
            threshold_high: High risk threshold
        """
        for name, prob in fracture_probabilities.items():
            if name in self.meshes:
                if prob < threshold_low:
                    color = FRACTURE_COLORS['normal']
                elif prob < threshold_high:
                    color = FRACTURE_COLORS['medium_risk']
                else:
                    color = FRACTURE_COLORS['high_risk']
                
                self.meshes[name]['color'] = color
    
    def render_multi_view(
        self,
        output_dir: Union[str, Path],
        views: List[str] = ['iso', 'xy', 'xz', 'yz'],
        image_size: Tuple[int, int] = (800, 800)
    ):
        """
        Render multiple views to files.
        
        Args:
            output_dir: Output directory
            views: List of view names
            image_size: Image dimensions
        """
        import pyvista as pv
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for view in views:
            plotter = pv.Plotter(off_screen=True, window_size=image_size)
            plotter.set_background(self.background_color)
            
            for name, data in self.meshes.items():
                pv_mesh = self._to_pyvista(data['mesh'])
                
                kwargs = {'opacity': data['opacity']}
                if data['color'] is not None:
                    kwargs['color'] = data['color']
                
                plotter.add_mesh(pv_mesh, **kwargs)
            
            plotter.camera_position = view
            plotter.screenshot(str(output_dir / f"view_{view}.png"))
            plotter.close()
        
        print(f"Saved {len(views)} views to {output_dir}")
    
    def create_animation(
        self,
        output_path: Union[str, Path],
        num_frames: int = 120,
        fps: int = 30
    ):
        """
        Create rotation animation.
        
        Args:
            output_path: Output video path
            num_frames: Number of frames
            fps: Frames per second
        """
        import pyvista as pv
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        plotter = pv.Plotter(off_screen=True)
        plotter.set_background(self.background_color)
        
        for name, data in self.meshes.items():
            pv_mesh = self._to_pyvista(data['mesh'])
            
            kwargs = {'opacity': data['opacity']}
            if data['color'] is not None:
                kwargs['color'] = data['color']
            
            plotter.add_mesh(pv_mesh, **kwargs)
        
        # Open movie file
        plotter.open_gif(str(output_path)) if output_path.suffix == '.gif' else \
            plotter.open_movie(str(output_path), framerate=fps)
        
        # Rotate camera
        plotter.camera_position = 'iso'
        
        for i in range(num_frames):
            angle = 360 * i / num_frames
            plotter.camera.azimuth = angle
            plotter.write_frame()
        
        plotter.close()
        print(f"Animation saved to {output_path}")


def visualize_mesh(
    mesh,
    color: Tuple[float, float, float] = (0.7, 0.7, 0.7),
    output_path: Optional[Union[str, Path]] = None
):
    """
    Convenience function for single mesh visualization.
    
    Args:
        mesh: Mesh to visualize
        color: Mesh color
        output_path: Optional screenshot path
    """
    viewer = MeshViewer()
    viewer.add_mesh('mesh', mesh, color=color)
    viewer.show(screenshot=output_path)


def visualize_vertebrae(
    vertebrae_meshes: Dict[str, any],
    fracture_probs: Optional[Dict[str, float]] = None,
    output_path: Optional[Union[str, Path]] = None
):
    """
    Visualize vertebrae with optional fracture highlighting.
    
    Args:
        vertebrae_meshes: Dictionary of vertebra name -> mesh
        fracture_probs: Optional fracture probabilities
        output_path: Optional screenshot path
    """
    viewer = MeshViewer()
    viewer.add_vertebrae(vertebrae_meshes)
    
    if fracture_probs is not None:
        viewer.highlight_fractures(fracture_probs)
    
    viewer.show(screenshot=output_path)


if __name__ == "__main__":
    import sys
    import trimesh
    
    if len(sys.argv) >= 2:
        mesh_path = sys.argv[1]
        
        print(f"Loading {mesh_path}...")
        mesh = trimesh.load(mesh_path)
        
        print(f"Vertices: {len(mesh.vertices)}")
        print(f"Faces: {len(mesh.faces)}")
        
        visualize_mesh(mesh)
    else:
        print("Usage: python mesh_viewer.py <mesh.ply>")
