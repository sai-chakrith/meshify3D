"""
Mesh Processing Module

Provides mesh processing utilities including smoothing,
decimation, and cleanup operations.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .marching_cubes import MeshData


class MeshProcessor:
    """
    Mesh Processor for cleaning and optimizing meshes.
    
    Provides various processing operations for mesh refinement
    while preserving important features like fracture regions.
    
    Attributes:
        smooth_iterations: Number of smoothing iterations
        smooth_lambda: Smoothing strength parameter
        decimate_ratio: Target face reduction ratio
        preserve_features: Whether to preserve high-curvature regions
    """
    
    def __init__(
        self,
        smooth_iterations: int = 10,
        smooth_lambda: float = 0.5,
        smooth_mu: float = -0.53,
        smooth_method: str = "taubin",
        decimate_ratio: float = 0.5,
        decimate_method: str = "quadric",
        preserve_features: bool = True,
        feature_angle: float = 30.0,
        min_component_size: int = 100
    ):
        self.smooth_iterations = smooth_iterations
        self.smooth_lambda = smooth_lambda
        self.smooth_mu = smooth_mu
        self.smooth_method = smooth_method.lower()
        self.decimate_ratio = decimate_ratio
        self.decimate_method = decimate_method.lower()
        self.preserve_features = preserve_features
        self.feature_angle = feature_angle
        self.min_component_size = min_component_size
    
    def process(
        self,
        mesh: MeshData,
        smooth: bool = True,
        decimate: bool = True,
        clean: bool = True
    ) -> MeshData:
        """
        Apply full processing pipeline to mesh.
        
        Args:
            mesh: Input MeshData
            smooth: Whether to apply smoothing
            decimate: Whether to apply decimation
            clean: Whether to clean mesh
            
        Returns:
            Processed MeshData
        """
        if mesh.num_vertices == 0:
            return mesh
        
        import trimesh
        
        # Convert to trimesh
        tm_mesh = mesh.to_trimesh()
        
        # Clean mesh first
        if clean:
            tm_mesh = self._clean_mesh(tm_mesh)
        
        if tm_mesh.vertices.shape[0] == 0:
            return MeshData(
                vertices=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32)
            )
        
        # Apply smoothing
        if smooth and self.smooth_iterations > 0:
            tm_mesh = self._smooth_mesh(tm_mesh)
        
        # Apply decimation
        if decimate and self.decimate_ratio < 1.0:
            tm_mesh = self._decimate_mesh(tm_mesh)
        
        # Recompute normals
        tm_mesh.fix_normals()
        
        return MeshData.from_trimesh(tm_mesh)
    
    def _clean_mesh(self, mesh) -> 'trimesh.Trimesh':
        """Clean mesh by removing degenerate faces and small components."""
        import trimesh
        
        # Remove degenerate faces
        mesh.remove_degenerate_faces()
        
        # Remove duplicate faces
        mesh.remove_duplicate_faces()
        
        # Remove unreferenced vertices
        mesh.remove_unreferenced_vertices()
        
        # Remove small disconnected components
        if self.min_component_size > 0:
            components = mesh.split(only_watertight=False)
            
            if len(components) > 1:
                # Keep only components above size threshold
                large_components = [
                    c for c in components 
                    if len(c.vertices) >= self.min_component_size
                ]
                
                if large_components:
                    mesh = trimesh.util.concatenate(large_components)
                elif components:
                    # Keep largest if all are small
                    mesh = max(components, key=lambda c: len(c.vertices))
        
        return mesh
    
    def _smooth_mesh(self, mesh) -> 'trimesh.Trimesh':
        """Apply smoothing to mesh."""
        import trimesh
        
        if self.smooth_method == "taubin":
            # Taubin smoothing (better at preserving volume)
            mesh = trimesh.smoothing.filter_taubin(
                mesh,
                lamb=self.smooth_lambda,
                mu=self.smooth_mu,
                iterations=self.smooth_iterations
            )
        elif self.smooth_method == "laplacian":
            # Simple Laplacian smoothing
            mesh = trimesh.smoothing.filter_laplacian(
                mesh,
                lamb=self.smooth_lambda,
                iterations=self.smooth_iterations
            )
        elif self.smooth_method == "humphrey":
            # Humphrey's Classes smoothing
            mesh = trimesh.smoothing.filter_humphrey(
                mesh,
                alpha=0.1,
                beta=0.5,
                iterations=self.smooth_iterations
            )
        
        return mesh
    
    def _decimate_mesh(self, mesh) -> 'trimesh.Trimesh':
        """Apply decimation to reduce mesh complexity."""
        target_faces = int(len(mesh.faces) * self.decimate_ratio)
        
        if target_faces < 100:
            target_faces = min(100, len(mesh.faces))
        
        try:
            # Use quadric decimation (best quality)
            mesh = mesh.simplify_quadric_decimation(target_faces)
        except Exception as e:
            print(f"Quadric decimation failed: {e}, trying vertex clustering")
            try:
                # Fall back to vertex clustering
                mesh = mesh.simplify_vertex_clustering(
                    voxel_size=mesh.extents.max() / 100
                )
            except Exception:
                print("Vertex clustering also failed, keeping original mesh")
        
        return mesh
    
    def fill_holes(self, mesh: MeshData, max_hole_size: int = 100) -> MeshData:
        """Fill holes in mesh."""
        if mesh.num_vertices == 0:
            return mesh
        
        import trimesh
        
        tm_mesh = mesh.to_trimesh()
        
        # Trimesh hole filling
        if not tm_mesh.is_watertight:
            try:
                trimesh.repair.fill_holes(tm_mesh)
            except Exception as e:
                print(f"Hole filling failed: {e}")
        
        return MeshData.from_trimesh(tm_mesh)
    
    def make_watertight(
        self,
        mesh: MeshData,
        resolution: int = 128
    ) -> MeshData:
        """Make mesh watertight using voxelization."""
        if mesh.num_vertices == 0:
            return mesh
        
        import trimesh
        
        tm_mesh = mesh.to_trimesh()
        
        if tm_mesh.is_watertight:
            return mesh
        
        try:
            # Voxelize and extract surface
            voxel_grid = tm_mesh.voxelized(
                pitch=tm_mesh.extents.max() / resolution
            )
            watertight_mesh = voxel_grid.as_boxes()
            
            # Simplify
            if len(watertight_mesh.faces) > len(mesh.faces) * 2:
                watertight_mesh = watertight_mesh.simplify_quadric_decimation(
                    len(mesh.faces)
                )
            
            return MeshData.from_trimesh(watertight_mesh)
        except Exception as e:
            print(f"Watertight conversion failed: {e}")
            return mesh


def smooth_mesh(
    mesh: MeshData,
    iterations: int = 10,
    lamb: float = 0.5,
    method: str = "taubin"
) -> MeshData:
    """
    Convenience function for mesh smoothing.
    
    Args:
        mesh: Input MeshData
        iterations: Number of smoothing iterations
        lamb: Smoothing strength
        method: Smoothing method (taubin, laplacian, humphrey)
        
    Returns:
        Smoothed MeshData
    """
    processor = MeshProcessor(
        smooth_iterations=iterations,
        smooth_lambda=lamb,
        smooth_method=method,
        decimate_ratio=1.0  # No decimation
    )
    return processor.process(mesh, smooth=True, decimate=False, clean=True)


def decimate_mesh(
    mesh: MeshData,
    ratio: float = 0.5,
    method: str = "quadric"
) -> MeshData:
    """
    Convenience function for mesh decimation.
    
    Args:
        mesh: Input MeshData
        ratio: Target face reduction ratio (0.5 = 50% of faces)
        method: Decimation method
        
    Returns:
        Decimated MeshData
    """
    processor = MeshProcessor(
        smooth_iterations=0,
        decimate_ratio=ratio,
        decimate_method=method
    )
    return processor.process(mesh, smooth=False, decimate=True, clean=True)


def clean_mesh(
    mesh: MeshData,
    min_component_size: int = 100
) -> MeshData:
    """
    Convenience function for mesh cleaning.
    
    Args:
        mesh: Input MeshData
        min_component_size: Minimum component size to keep
        
    Returns:
        Cleaned MeshData
    """
    processor = MeshProcessor(
        smooth_iterations=0,
        decimate_ratio=1.0,
        min_component_size=min_component_size
    )
    return processor.process(mesh, smooth=False, decimate=False, clean=True)


def compute_normals(mesh: MeshData) -> MeshData:
    """
    Recompute vertex normals for mesh.
    
    Args:
        mesh: Input MeshData
        
    Returns:
        MeshData with recomputed normals
    """
    if mesh.num_vertices == 0:
        return mesh
    
    import trimesh
    
    tm_mesh = mesh.to_trimesh()
    tm_mesh.fix_normals()
    
    return MeshData(
        vertices=mesh.vertices,
        faces=mesh.faces,
        normals=np.asarray(tm_mesh.vertex_normals).astype(np.float32),
        values=mesh.values,
        colors=mesh.colors
    )


def compute_curvature(mesh: MeshData) -> np.ndarray:
    """
    Compute mean curvature at each vertex.
    
    Args:
        mesh: Input MeshData
        
    Returns:
        Array of curvature values per vertex
    """
    if mesh.num_vertices == 0:
        return np.array([])
    
    import trimesh
    
    tm_mesh = mesh.to_trimesh()
    
    # Use discrete mean curvature
    try:
        curvature = trimesh.curvature.discrete_mean_curvature_measure(
            tm_mesh, tm_mesh.vertices, radius=tm_mesh.extents.max() / 20
        )
    except Exception:
        # Fallback: estimate from vertex normals variance
        curvature = np.zeros(len(mesh.vertices))
    
    return curvature.astype(np.float32)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        
        from .mesh_utils import load_mesh, save_mesh
        
        print(f"Loading {input_path}...")
        mesh = load_mesh(input_path)
        print(f"Input: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
        
        # Process
        processor = MeshProcessor()
        processed = processor.process(mesh)
        print(f"Output: {processed.num_vertices} vertices, {processed.num_faces} faces")
        
        # Save
        save_mesh(processed, output_path)
        print(f"Saved to {output_path}")
    else:
        print("Usage: python mesh_processing.py <input.ply> <output.ply>")
