"""
Volume Viewer Module

Provides visualization tools for volumetric CT data.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


class VolumeViewer:
    """
    Volume Viewer for CT Scans.
    
    Provides 2D slice viewing and 3D volume rendering.
    
    Attributes:
        volume: 3D numpy array
        spacing: Voxel spacing
        colormap: Colormap for visualization
    """
    
    def __init__(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        colormap: str = "bone",
        window_center: float = 400,
        window_width: float = 1800
    ):
        self.volume = volume
        self.spacing = spacing
        self.colormap = colormap
        self.window_center = window_center
        self.window_width = window_width
        
        # Apply windowing
        self.display_volume = self._apply_window(volume)
    
    def _apply_window(self, volume: np.ndarray) -> np.ndarray:
        """Apply HU windowing for display."""
        low = self.window_center - self.window_width / 2
        high = self.window_center + self.window_width / 2
        windowed = np.clip(volume, low, high)
        windowed = (windowed - low) / (high - low)
        return windowed.astype(np.float32)
    
    def show_slice(
        self,
        axis: int = 2,
        slice_idx: Optional[int] = None,
        overlay: Optional[np.ndarray] = None,
        overlay_alpha: float = 0.3,
        figsize: Tuple[int, int] = (10, 10),
        title: Optional[str] = None
    ):
        """
        Display a 2D slice from the volume.
        
        Args:
            axis: Axis to slice along (0=axial, 1=coronal, 2=sagittal)
            slice_idx: Slice index (default: middle)
            overlay: Optional segmentation overlay
            overlay_alpha: Overlay transparency
            figsize: Figure size
            title: Plot title
        """
        import matplotlib.pyplot as plt
        
        if slice_idx is None:
            slice_idx = self.volume.shape[axis] // 2
        
        # Extract slice
        if axis == 0:
            slice_data = self.display_volume[slice_idx, :, :]
            if overlay is not None:
                overlay_slice = overlay[slice_idx, :, :]
        elif axis == 1:
            slice_data = self.display_volume[:, slice_idx, :]
            if overlay is not None:
                overlay_slice = overlay[:, slice_idx, :]
        else:
            slice_data = self.display_volume[:, :, slice_idx]
            if overlay is not None:
                overlay_slice = overlay[:, :, slice_idx]
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Show CT slice
        im = ax.imshow(slice_data, cmap=self.colormap, aspect='auto')
        
        # Show overlay
        if overlay is not None:
            # Create colorful overlay for different labels
            overlay_rgb = self._labels_to_rgb(overlay_slice)
            ax.imshow(overlay_rgb, alpha=overlay_alpha)
        
        # Configure plot
        axis_names = ['Axial', 'Coronal', 'Sagittal']
        if title is None:
            title = f"{axis_names[axis]} View (Slice {slice_idx})"
        ax.set_title(title)
        ax.axis('off')
        
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        
        return fig
    
    def show_multi_slice(
        self,
        num_slices: int = 9,
        axis: int = 0,
        overlay: Optional[np.ndarray] = None,
        figsize: Tuple[int, int] = (15, 15)
    ):
        """
        Display multiple slices in a grid.
        
        Args:
            num_slices: Number of slices to show
            axis: Slice axis
            overlay: Optional segmentation overlay
            figsize: Figure size
        """
        import matplotlib.pyplot as plt
        
        # Calculate grid size
        ncols = int(np.ceil(np.sqrt(num_slices)))
        nrows = int(np.ceil(num_slices / ncols))
        
        # Calculate slice indices
        max_idx = self.volume.shape[axis]
        indices = np.linspace(0, max_idx - 1, num_slices).astype(int)
        
        # Create figure
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        axes = np.atleast_2d(axes)
        
        for i, idx in enumerate(indices):
            row, col = i // ncols, i % ncols
            ax = axes[row, col]
            
            # Extract slice
            if axis == 0:
                slice_data = self.display_volume[idx, :, :]
            elif axis == 1:
                slice_data = self.display_volume[:, idx, :]
            else:
                slice_data = self.display_volume[:, :, idx]
            
            ax.imshow(slice_data, cmap=self.colormap, aspect='auto')
            ax.set_title(f"Slice {idx}")
            ax.axis('off')
        
        # Hide empty subplots
        for i in range(num_slices, nrows * ncols):
            row, col = i // ncols, i % ncols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        return fig
    
    def _labels_to_rgb(self, labels: np.ndarray) -> np.ndarray:
        """Convert label mask to RGB for visualization."""
        import matplotlib.pyplot as plt
        
        # Get colormap for labels
        num_labels = int(labels.max()) + 1
        cmap = plt.get_cmap('tab20', num_labels)
        
        # Create RGB image
        rgb = np.zeros((*labels.shape, 4), dtype=np.float32)
        
        for label in range(1, num_labels):  # Skip background
            mask = labels == label
            if mask.any():
                color = cmap(label)
                rgb[mask] = color
        
        return rgb
    
    def render_3d(
        self,
        threshold: float = 0.3,
        opacity: str = "sigmoid",
        opacity_scale: float = 1.0,
        cmap: Optional[str] = None,
        mask: Optional[np.ndarray] = None
    ):
        """
        Render volume in 3D using PyVista.
        
        Args:
            threshold: Isosurface threshold
            opacity: Opacity transfer function
            opacity_scale: Opacity scaling factor
            cmap: Colormap for rendering
            mask: Optional mask to apply
        """
        import pyvista as pv
        
        # Create PyVista grid
        grid = pv.ImageData(
            dimensions=np.array(self.volume.shape) + 1,
            spacing=self.spacing
        )
        
        # Apply mask if provided
        vol = self.display_volume.copy()
        if mask is not None:
            vol = vol * (mask > 0)
        
        grid.cell_data['values'] = vol.flatten(order='F')
        
        # Create plotter
        plotter = pv.Plotter()
        
        # Add volume
        plotter.add_volume(
            grid,
            scalars='values',
            cmap=cmap or self.colormap,
            opacity=opacity,
            opacity_unit_distance=np.mean(self.spacing),
        )
        
        plotter.show_axes()
        plotter.show()
        
        return plotter
    
    def save_slices(
        self,
        output_dir: Union[str, Path],
        axis: int = 0,
        format: str = "png"
    ):
        """
        Save all slices to files.
        
        Args:
            output_dir: Output directory
            axis: Slice axis
            format: Image format
        """
        import imageio
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        num_slices = self.volume.shape[axis]
        
        for i in range(num_slices):
            if axis == 0:
                slice_data = self.display_volume[i, :, :]
            elif axis == 1:
                slice_data = self.display_volume[:, i, :]
            else:
                slice_data = self.display_volume[:, :, i]
            
            # Normalize to 0-255
            slice_uint8 = (slice_data * 255).astype(np.uint8)
            
            imageio.imwrite(
                str(output_dir / f"slice_{i:04d}.{format}"),
                slice_uint8
            )
        
        print(f"Saved {num_slices} slices to {output_dir}")


def render_volume_slice(
    volume: np.ndarray,
    slice_idx: int,
    axis: int = 0,
    output_path: Optional[Union[str, Path]] = None
) -> np.ndarray:
    """
    Convenience function for single slice rendering.
    
    Args:
        volume: 3D volume
        slice_idx: Slice index
        axis: Slice axis
        output_path: Optional output path
        
    Returns:
        Slice as 2D array
    """
    viewer = VolumeViewer(volume)
    fig = viewer.show_slice(axis=axis, slice_idx=slice_idx)
    
    if output_path is not None:
        fig.savefig(str(output_path), dpi=150, bbox_inches='tight')
    
    import matplotlib.pyplot as plt
    plt.close(fig)
    
    # Return slice data
    if axis == 0:
        return viewer.display_volume[slice_idx, :, :]
    elif axis == 1:
        return viewer.display_volume[:, slice_idx, :]
    else:
        return viewer.display_volume[:, :, slice_idx]


def render_volume_3d(
    volume: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    threshold: float = 0.3,
    output_path: Optional[Union[str, Path]] = None
):
    """
    Convenience function for 3D volume rendering.
    
    Args:
        volume: 3D volume
        spacing: Voxel spacing
        threshold: Isosurface threshold
        output_path: Optional output path for screenshot
    """
    viewer = VolumeViewer(volume, spacing=spacing)
    plotter = viewer.render_3d(threshold=threshold)
    
    if output_path is not None:
        plotter.screenshot(str(output_path))
    
    return plotter


if __name__ == "__main__":
    import sys
    import nibabel as nib
    
    if len(sys.argv) >= 2:
        input_path = sys.argv[1]
        
        print(f"Loading {input_path}...")
        nii = nib.load(input_path)
        volume = nii.get_fdata()
        
        # Get spacing
        affine = nii.affine
        spacing = tuple(abs(affine[i, i]) for i in range(3))
        
        print(f"Volume shape: {volume.shape}")
        print(f"Spacing: {spacing}")
        
        viewer = VolumeViewer(volume, spacing)
        viewer.show_multi_slice(num_slices=9)
        
        import matplotlib.pyplot as plt
        plt.show()
    else:
        print("Usage: python volume_viewer.py <volume.nii.gz>")
