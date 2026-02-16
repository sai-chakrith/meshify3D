"""
Marching Cubes Module

Provides isosurface extraction from volumetric data using
the Marching Cubes algorithm.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class MeshData:
    """Container for mesh data."""
    vertices: np.ndarray  # (N, 3) vertex positions
    faces: np.ndarray     # (M, 3) triangle indices
    normals: Optional[np.ndarray] = None  # (N, 3) vertex normals
    values: Optional[np.ndarray] = None   # (N,) scalar values at vertices
    colors: Optional[np.ndarray] = None   # (N, 3) or (N, 4) vertex colors
    
    @property
    def num_vertices(self) -> int:
        return len(self.vertices)
    
    @property
    def num_faces(self) -> int:
        return len(self.faces)
    
    def to_trimesh(self):
        """Convert to trimesh.Trimesh object."""
        import trimesh
        
        mesh = trimesh.Trimesh(
            vertices=self.vertices,
            faces=self.faces,
            vertex_normals=self.normals,
            process=False
        )
        
        if self.colors is not None:
            mesh.visual.vertex_colors = self.colors
        
        return mesh
    
    @classmethod
    def from_trimesh(cls, mesh) -> 'MeshData':
        """Create from trimesh.Trimesh object."""
        colors = None
        if hasattr(mesh.visual, 'vertex_colors'):
            colors = np.asarray(mesh.visual.vertex_colors)
        
        return cls(
            vertices=np.asarray(mesh.vertices),
            faces=np.asarray(mesh.faces),
            normals=np.asarray(mesh.vertex_normals) if mesh.vertex_normals is not None else None,
            colors=colors
        )


class MarchingCubesExtractor:
    """
    Marching Cubes Isosurface Extractor.
    
    Extracts triangle mesh surfaces from volumetric data
    using the Marching Cubes algorithm.
    
    Attributes:
        method: Algorithm variant (lewiner, lorensen)
        level: Isosurface level value
        step_size: Sampling step size (1 = full resolution)
        allow_degenerate: Whether to allow zero-area triangles
        gradient_direction: Direction for gradient computation
    """
    
    def __init__(
        self,
        method: str = "lewiner",
        level: float = 0.5,
        step_size: int = 1,
        allow_degenerate: bool = False,
        gradient_direction: str = "descent",
        smooth_input: bool = True,
        smooth_sigma: float = 0.5
    ):
        self.method = method.lower()
        self.level = level
        self.step_size = step_size
        self.allow_degenerate = allow_degenerate
        self.gradient_direction = gradient_direction
        self.smooth_input = smooth_input
        self.smooth_sigma = smooth_sigma
    
    def extract(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        mask: Optional[np.ndarray] = None,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> MeshData:
        """
        Extract isosurface from volumetric data.
        
        Args:
            volume: 3D numpy array (binary mask or scalar field)
            spacing: Voxel spacing in (z, y, x) order
            mask: Optional mask to limit extraction region
            origin: Origin offset for vertex positions
            
        Returns:
            MeshData with vertices, faces, and normals
        """
        from skimage.measure import marching_cubes
        
        # Prepare input volume
        volume = volume.astype(np.float32)
        
        # Apply mask if provided
        if mask is not None:
            volume = volume * (mask > 0)
        
        # Smooth input to reduce artifacts
        if self.smooth_input:
            volume = ndimage.gaussian_filter(volume, sigma=self.smooth_sigma)
        
        # Check if volume has valid values
        if volume.max() <= self.level:
            print("Warning: Volume maximum below isosurface level, returning empty mesh")
            return MeshData(
                vertices=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32),
                normals=np.zeros((0, 3), dtype=np.float32)
            )
        
        # Run marching cubes
        try:
            verts, faces, normals, values = marching_cubes(
                volume,
                level=self.level,
                spacing=spacing,
                step_size=self.step_size,
                allow_degenerate=self.allow_degenerate,
                gradient_direction=self.gradient_direction,
                method=self.method
            )
        except Exception as e:
            print(f"Marching cubes failed: {e}")
            return MeshData(
                vertices=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32),
                normals=np.zeros((0, 3), dtype=np.float32)
            )
        
        # Apply origin offset
        verts = verts + np.array(origin)
        
        # Ensure correct data types
        verts = verts.astype(np.float32)
        faces = faces.astype(np.int32)
        normals = normals.astype(np.float32)
        
        return MeshData(
            vertices=verts,
            faces=faces,
            normals=normals,
            values=values.astype(np.float32) if values is not None else None
        )
    
    def extract_multilabel(
        self,
        label_volume: np.ndarray,
        labels: Optional[List[int]] = None,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> Dict[int, MeshData]:
        """
        Extract meshes from multi-label volume.
        
        Args:
            label_volume: 3D numpy array with integer labels
            labels: List of labels to extract (None = all non-zero)
            spacing: Voxel spacing
            
        Returns:
            Dictionary of label -> MeshData
        """
        if labels is None:
            labels = list(np.unique(label_volume))
            labels = [l for l in labels if l > 0]  # Exclude background
        
        meshes = {}
        
        for label in labels:
            print(f"Extracting mesh for label {label}...")
            mask = (label_volume == label).astype(np.float32)
            
            if mask.sum() > 0:
                mesh = self.extract(mask, spacing)
                if mesh.num_vertices > 0:
                    meshes[label] = mesh
        
        return meshes


def extract_surface(
    volume: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    level: float = 0.5,
    smooth: bool = True,
    **kwargs
) -> MeshData:
    """
    Convenience function for surface extraction.
    
    Args:
        volume: 3D numpy array
        spacing: Voxel spacing
        level: Isosurface level
        smooth: Whether to smooth input
        **kwargs: Additional arguments for MarchingCubesExtractor
        
    Returns:
        MeshData with extracted surface
    """
    extractor = MarchingCubesExtractor(
        level=level,
        smooth_input=smooth,
        **kwargs
    )
    return extractor.extract(volume, spacing)


def extract_vertebra_meshes(
    vertebrae_masks: Dict[str, np.ndarray],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    smooth: bool = True,
    **kwargs
) -> Dict[str, MeshData]:
    """
    Extract meshes for individual vertebrae.
    
    Args:
        vertebrae_masks: Dictionary of vertebra_name -> mask
        spacing: Voxel spacing
        smooth: Whether to smooth input
        **kwargs: Additional arguments for MarchingCubesExtractor
        
    Returns:
        Dictionary of vertebra_name -> MeshData
    """
    extractor = MarchingCubesExtractor(smooth_input=smooth, **kwargs)
    
    meshes = {}
    
    for name, mask in vertebrae_masks.items():
        print(f"Extracting mesh for {name}...")
        
        if mask.sum() > 0:
            mesh = extractor.extract(mask, spacing)
            if mesh.num_vertices > 0:
                meshes[name] = mesh
                print(f"  {mesh.num_vertices} vertices, {mesh.num_faces} faces")
            else:
                print(f"  Warning: Empty mesh for {name}")
    
    return meshes


def extract_from_nifti(
    nifti_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    level: float = 0.5
) -> MeshData:
    """
    Extract mesh from NIfTI file.
    
    Args:
        nifti_path: Path to NIfTI file
        output_path: Optional output path for mesh
        level: Isosurface level
        
    Returns:
        MeshData with extracted surface
    """
    import nibabel as nib
    
    nifti_path = Path(nifti_path)
    
    print(f"Loading {nifti_path}...")
    nii = nib.load(str(nifti_path))
    volume = nii.get_fdata()
    affine = nii.affine
    
    # Get spacing from affine
    spacing = tuple(abs(affine[i, i]) for i in range(3))
    spacing = (spacing[2], spacing[1], spacing[0])  # z, y, x
    
    print(f"Volume shape: {volume.shape}, spacing: {spacing}")
    
    # Extract mesh
    mesh = extract_surface(volume, spacing, level=level)
    
    print(f"Extracted: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
    
    # Save if output path provided
    if output_path is not None:
        from .mesh_utils import save_mesh
        save_mesh(mesh, output_path)
    
    return mesh


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 2:
        input_path = sys.argv[1]
        output_path = sys.argv[2] if len(sys.argv) > 2 else None
        
        if output_path is None:
            output_path = Path(input_path).with_suffix('.ply')
        
        mesh = extract_from_nifti(input_path, output_path)
        print(f"\nMesh saved to {output_path}")
    else:
        print("Usage: python marching_cubes.py <input.nii.gz> [output.ply]")
