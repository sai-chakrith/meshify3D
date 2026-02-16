"""
Mesh Utilities Module

Provides utility functions for mesh I/O, merging, and coloring.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .marching_cubes import MeshData


def save_mesh(
    mesh: MeshData,
    output_path: Union[str, Path],
    file_format: Optional[str] = None,
    binary: bool = True
) -> Path:
    """
    Save mesh to file.
    
    Args:
        mesh: MeshData to save
        output_path: Output file path
        file_format: File format (ply, obj, stl, glb)
        binary: Whether to use binary format
        
    Returns:
        Path to saved file
    """
    import trimesh
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Determine format from extension if not specified
    if file_format is None:
        file_format = output_path.suffix.lower().lstrip('.')
    
    # Convert to trimesh
    tm_mesh = mesh.to_trimesh()
    
    # Export
    if file_format == 'ply':
        # PLY with optional binary
        tm_mesh.export(
            str(output_path),
            file_type='ply',
            encoding='binary' if binary else 'ascii'
        )
    elif file_format == 'obj':
        tm_mesh.export(str(output_path), file_type='obj')
    elif file_format == 'stl':
        tm_mesh.export(str(output_path), file_type='stl')
    elif file_format == 'glb':
        tm_mesh.export(str(output_path), file_type='glb')
    elif file_format == 'gltf':
        tm_mesh.export(str(output_path), file_type='gltf')
    else:
        # Default to trimesh auto-detection
        tm_mesh.export(str(output_path))
    
    return output_path


def load_mesh(input_path: Union[str, Path]) -> MeshData:
    """
    Load mesh from file.
    
    Args:
        input_path: Path to mesh file
        
    Returns:
        MeshData object
    """
    import trimesh
    
    input_path = Path(input_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {input_path}")
    
    tm_mesh = trimesh.load(str(input_path), force='mesh')
    
    return MeshData.from_trimesh(tm_mesh)


def merge_meshes(
    meshes: List[MeshData],
    labels: Optional[List[int]] = None
) -> MeshData:
    """
    Merge multiple meshes into one.
    
    Args:
        meshes: List of MeshData objects
        labels: Optional labels for each mesh (stored in values)
        
    Returns:
        Combined MeshData
    """
    if not meshes:
        return MeshData(
            vertices=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32)
        )
    
    if len(meshes) == 1:
        return meshes[0]
    
    import trimesh
    
    tm_meshes = [m.to_trimesh() for m in meshes]
    
    # Add labels as vertex attributes if provided
    if labels is not None:
        for i, (mesh, label) in enumerate(zip(tm_meshes, labels)):
            mesh.metadata['label'] = label
    
    # Concatenate meshes
    combined = trimesh.util.concatenate(tm_meshes)
    
    result = MeshData.from_trimesh(combined)
    
    # Create values array from labels
    if labels is not None:
        values = np.zeros(result.num_vertices, dtype=np.float32)
        vertex_offset = 0
        for mesh, label in zip(meshes, labels):
            values[vertex_offset:vertex_offset + mesh.num_vertices] = label
            vertex_offset += mesh.num_vertices
        result.values = values
    
    return result


def color_mesh_by_label(
    mesh: MeshData,
    labels: np.ndarray,
    colormap: str = "rainbow",
    alpha: float = 1.0
) -> MeshData:
    """
    Color mesh vertices by label values.
    
    Args:
        mesh: Input MeshData
        labels: Label values per vertex (N,)
        colormap: Matplotlib colormap name
        alpha: Alpha value for colors
        
    Returns:
        MeshData with vertex colors
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    
    # Normalize labels to 0-1
    unique_labels = np.unique(labels)
    num_labels = len(unique_labels)
    
    # Create colormap
    cmap = plt.get_cmap(colormap)
    
    # Assign colors
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    normalized = np.array([label_to_idx[l] for l in labels]) / max(num_labels - 1, 1)
    
    colors = cmap(normalized)
    colors[:, 3] = alpha  # Set alpha
    
    # Convert to uint8
    colors = (colors * 255).astype(np.uint8)
    
    return MeshData(
        vertices=mesh.vertices,
        faces=mesh.faces,
        normals=mesh.normals,
        values=mesh.values,
        colors=colors
    )


def color_mesh_by_fracture(
    mesh: MeshData,
    fracture_probability: np.ndarray,
    normal_color: Tuple[int, int, int] = (230, 230, 230),
    fracture_color: Tuple[int, int, int] = (255, 50, 50),
    high_risk_color: Tuple[int, int, int] = (255, 150, 0),
    threshold: float = 0.3,
    high_threshold: float = 0.7,
    alpha: int = 255
) -> MeshData:
    """
    Color mesh by fracture probability.
    
    Args:
        mesh: Input MeshData
        fracture_probability: Probability values per vertex (0-1)
        normal_color: RGB color for normal regions
        fracture_color: RGB color for high-probability fractures
        high_risk_color: RGB color for medium-probability regions
        threshold: Threshold for medium risk
        high_threshold: Threshold for high risk
        alpha: Alpha value
        
    Returns:
        MeshData with fracture-colored vertices
    """
    # Ensure probability is in range 0-1
    prob = np.clip(fracture_probability, 0, 1)
    
    # Initialize colors
    colors = np.zeros((len(prob), 4), dtype=np.uint8)
    colors[:, 3] = alpha
    
    # Normal regions
    normal_mask = prob < threshold
    colors[normal_mask, :3] = normal_color
    
    # Medium risk
    medium_mask = (prob >= threshold) & (prob < high_threshold)
    colors[medium_mask, :3] = high_risk_color
    
    # High risk
    high_mask = prob >= high_threshold
    colors[high_mask, :3] = fracture_color
    
    # Blend based on probability for smooth transitions
    for i in range(len(prob)):
        if threshold <= prob[i] < high_threshold:
            t = (prob[i] - threshold) / (high_threshold - threshold)
            colors[i, :3] = (
                np.array(normal_color) * (1 - t) +
                np.array(high_risk_color) * t
            ).astype(np.uint8)
        elif prob[i] >= high_threshold:
            t = min((prob[i] - high_threshold) / (1 - high_threshold + 0.001), 1)
            colors[i, :3] = (
                np.array(high_risk_color) * (1 - t) +
                np.array(fracture_color) * t
            ).astype(np.uint8)
    
    return MeshData(
        vertices=mesh.vertices,
        faces=mesh.faces,
        normals=mesh.normals,
        values=prob.astype(np.float32),
        colors=colors
    )


def color_mesh_by_values(
    mesh: MeshData,
    values: np.ndarray,
    colormap: str = "bone",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    alpha: float = 1.0
) -> MeshData:
    """
    Color mesh vertices by scalar values using a colormap.
    
    Args:
        mesh: Input MeshData
        values: Scalar values per vertex
        colormap: Matplotlib colormap name
        vmin: Minimum value for normalization
        vmax: Maximum value for normalization
        alpha: Alpha value
        
    Returns:
        MeshData with vertex colors
    """
    import matplotlib.pyplot as plt
    
    if vmin is None:
        vmin = values.min()
    if vmax is None:
        vmax = values.max()
    
    # Normalize values
    normalized = (values - vmin) / (vmax - vmin + 1e-8)
    normalized = np.clip(normalized, 0, 1)
    
    # Apply colormap
    cmap = plt.get_cmap(colormap)
    colors = cmap(normalized)
    colors[:, 3] = alpha
    
    # Convert to uint8
    colors = (colors * 255).astype(np.uint8)
    
    return MeshData(
        vertices=mesh.vertices,
        faces=mesh.faces,
        normals=mesh.normals,
        values=values.astype(np.float32),
        colors=colors
    )


def compute_mesh_statistics(
    mesh: MeshData,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> Dict:
    """
    Compute mesh statistics.
    
    Args:
        mesh: Input MeshData
        spacing: Voxel spacing for volume computation
        
    Returns:
        Dictionary with statistics
    """
    import trimesh
    
    if mesh.num_vertices == 0:
        return {
            'num_vertices': 0,
            'num_faces': 0,
            'surface_area': 0,
            'volume': 0,
            'is_watertight': False,
        }
    
    tm_mesh = mesh.to_trimesh()
    
    stats = {
        'num_vertices': mesh.num_vertices,
        'num_faces': mesh.num_faces,
        'surface_area': float(tm_mesh.area),
        'is_watertight': tm_mesh.is_watertight,
        'euler_number': tm_mesh.euler_number,
        'bounds': {
            'min': mesh.vertices.min(axis=0).tolist(),
            'max': mesh.vertices.max(axis=0).tolist(),
        },
        'centroid': mesh.vertices.mean(axis=0).tolist(),
    }
    
    if tm_mesh.is_watertight:
        stats['volume'] = float(tm_mesh.volume)
    else:
        stats['volume'] = None
    
    # Edge length statistics
    edges = tm_mesh.edges_unique
    edge_lengths = np.linalg.norm(
        mesh.vertices[edges[:, 0]] - mesh.vertices[edges[:, 1]],
        axis=1
    )
    stats['edge_length'] = {
        'min': float(edge_lengths.min()),
        'max': float(edge_lengths.max()),
        'mean': float(edge_lengths.mean()),
        'std': float(edge_lengths.std()),
    }
    
    return stats


def export_mesh_for_gsplat(
    mesh: MeshData,
    output_path: Union[str, Path],
    include_normals: bool = True,
    include_colors: bool = True
) -> Path:
    """
    Export mesh in PLY format suitable for Gaussian Splatting initialization.
    
    Args:
        mesh: Input MeshData
        output_path: Output file path
        include_normals: Include vertex normals
        include_colors: Include vertex colors
        
    Returns:
        Path to saved file
    """
    from plyfile import PlyData, PlyElement
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Prepare vertex data
    vertex_dtype = [
        ('x', 'f4'),
        ('y', 'f4'),
        ('z', 'f4'),
    ]
    
    if include_normals and mesh.normals is not None:
        vertex_dtype.extend([
            ('nx', 'f4'),
            ('ny', 'f4'),
            ('nz', 'f4'),
        ])
    
    if include_colors and mesh.colors is not None:
        vertex_dtype.extend([
            ('red', 'u1'),
            ('green', 'u1'),
            ('blue', 'u1'),
        ])
    
    # Create structured array
    vertices = np.empty(mesh.num_vertices, dtype=vertex_dtype)
    vertices['x'] = mesh.vertices[:, 0]
    vertices['y'] = mesh.vertices[:, 1]
    vertices['z'] = mesh.vertices[:, 2]
    
    if include_normals and mesh.normals is not None:
        vertices['nx'] = mesh.normals[:, 0]
        vertices['ny'] = mesh.normals[:, 1]
        vertices['nz'] = mesh.normals[:, 2]
    
    if include_colors and mesh.colors is not None:
        vertices['red'] = mesh.colors[:, 0]
        vertices['green'] = mesh.colors[:, 1]
        vertices['blue'] = mesh.colors[:, 2]
    
    # Create PLY elements
    vertex_element = PlyElement.describe(vertices, 'vertex')
    
    # Faces
    faces = np.empty(mesh.num_faces, dtype=[('vertex_indices', 'i4', (3,))])
    faces['vertex_indices'] = mesh.faces
    face_element = PlyElement.describe(faces, 'face')
    
    # Write PLY
    ply_data = PlyData([vertex_element, face_element], text=False)
    ply_data.write(str(output_path))
    
    return output_path


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        
        print(f"Loading {input_path}...")
        mesh = load_mesh(input_path)
        
        stats = compute_mesh_statistics(mesh)
        print("\nMesh Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        print(f"\nSaving to {output_path}...")
        save_mesh(mesh, output_path)
        print("Done!")
    else:
        print("Usage: python mesh_utils.py <input.ply> <output.ply>")
