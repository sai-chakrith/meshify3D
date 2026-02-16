"""
Mesh Generation Module for Cervical Spine CT Pipeline

This module handles 3D mesh generation from segmentation masks:
- Marching Cubes algorithm for isosurface extraction
- Mesh processing, smoothing, and decimation
- Mesh utilities and export functions
"""

from .marching_cubes import (
    MarchingCubesExtractor,
    extract_surface,
    extract_vertebra_meshes
)
from .mesh_processing import (
    MeshProcessor,
    smooth_mesh,
    decimate_mesh,
    clean_mesh,
    compute_normals
)
from .mesh_utils import (
    save_mesh,
    load_mesh,
    merge_meshes,
    color_mesh_by_label,
    color_mesh_by_fracture
)

__all__ = [
    # Marching Cubes
    "MarchingCubesExtractor",
    "extract_surface",
    "extract_vertebra_meshes",
    # Processing
    "MeshProcessor",
    "smooth_mesh",
    "decimate_mesh",
    "clean_mesh",
    "compute_normals",
    # Utilities
    "save_mesh",
    "load_mesh",
    "merge_meshes",
    "color_mesh_by_label",
    "color_mesh_by_fracture",
]
