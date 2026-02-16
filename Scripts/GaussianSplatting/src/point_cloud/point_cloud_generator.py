"""
Point Cloud Generator Module

Provides point cloud generation from meshes and volumes.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


@dataclass
class PointCloud:
    """Container for point cloud data."""
    positions: np.ndarray  # (N, 3) point positions
    normals: Optional[np.ndarray] = None  # (N, 3) point normals
    colors: Optional[np.ndarray] = None   # (N, 3) or (N, 4) RGB/RGBA
    features: Optional[np.ndarray] = None # (N, D) feature vectors
    labels: Optional[np.ndarray] = None   # (N,) point labels
    intensities: Optional[np.ndarray] = None  # (N,) intensity values
    
    @property
    def num_points(self) -> int:
        return len(self.positions)
    
    def subsample(self, num_points: int, method: str = "random") -> 'PointCloud':
        """
        Subsample point cloud.
        
        Args:
            num_points: Target number of points
            method: Subsampling method (random, farthest_point)
            
        Returns:
            Subsampled PointCloud
        """
        if num_points >= self.num_points:
            return self
        
        if method == "random":
            indices = np.random.choice(
                self.num_points, size=num_points, replace=False
            )
        elif method == "farthest_point":
            indices = self._farthest_point_sampling(num_points)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return self._subset(indices)
    
    def _farthest_point_sampling(self, num_points: int) -> np.ndarray:
        """Farthest point sampling for uniform coverage."""
        indices = np.zeros(num_points, dtype=np.int64)
        distances = np.full(self.num_points, np.inf)
        
        # Start from random point
        indices[0] = np.random.randint(self.num_points)
        
        for i in range(1, num_points):
            # Update distances to nearest selected point
            last_point = self.positions[indices[i - 1]]
            new_distances = np.linalg.norm(self.positions - last_point, axis=1)
            distances = np.minimum(distances, new_distances)
            
            # Select farthest point
            indices[i] = np.argmax(distances)
        
        return indices
    
    def _subset(self, indices: np.ndarray) -> 'PointCloud':
        """Create subset from indices."""
        return PointCloud(
            positions=self.positions[indices],
            normals=self.normals[indices] if self.normals is not None else None,
            colors=self.colors[indices] if self.colors is not None else None,
            features=self.features[indices] if self.features is not None else None,
            labels=self.labels[indices] if self.labels is not None else None,
            intensities=self.intensities[indices] if self.intensities is not None else None,
        )
    
    def merge(self, other: 'PointCloud') -> 'PointCloud':
        """Merge with another point cloud."""
        positions = np.vstack([self.positions, other.positions])
        
        normals = None
        if self.normals is not None and other.normals is not None:
            normals = np.vstack([self.normals, other.normals])
        
        colors = None
        if self.colors is not None and other.colors is not None:
            colors = np.vstack([self.colors, other.colors])
        
        features = None
        if self.features is not None and other.features is not None:
            features = np.vstack([self.features, other.features])
        
        labels = None
        if self.labels is not None and other.labels is not None:
            labels = np.concatenate([self.labels, other.labels])
        
        intensities = None
        if self.intensities is not None and other.intensities is not None:
            intensities = np.concatenate([self.intensities, other.intensities])
        
        return PointCloud(
            positions=positions,
            normals=normals,
            colors=colors,
            features=features,
            labels=labels,
            intensities=intensities,
        )
    
    def to_open3d(self):
        """Convert to Open3D point cloud."""
        import open3d as o3d
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.positions)
        
        if self.normals is not None:
            pcd.normals = o3d.utility.Vector3dVector(self.normals)
        
        if self.colors is not None:
            colors = self.colors[:, :3]
            if colors.max() > 1:
                colors = colors / 255.0
            pcd.colors = o3d.utility.Vector3dVector(colors)
        
        return pcd
    
    @classmethod
    def from_open3d(cls, pcd) -> 'PointCloud':
        """Create from Open3D point cloud."""
        import numpy as np
        
        positions = np.asarray(pcd.points).astype(np.float32)
        
        normals = None
        if pcd.has_normals():
            normals = np.asarray(pcd.normals).astype(np.float32)
        
        colors = None
        if pcd.has_colors():
            colors = (np.asarray(pcd.colors) * 255).astype(np.uint8)
        
        return cls(
            positions=positions,
            normals=normals,
            colors=colors,
        )
    
    def save(self, output_path: Union[str, Path], binary: bool = True):
        """Save point cloud to PLY file."""
        from plyfile import PlyData, PlyElement
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Build dtype
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
        
        if self.normals is not None:
            dtype.extend([('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4')])
        
        if self.colors is not None:
            dtype.extend([('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
        
        if self.intensities is not None:
            dtype.append(('intensity', 'f4'))
        
        if self.labels is not None:
            dtype.append(('label', 'i4'))
        
        # Create structured array
        data = np.empty(self.num_points, dtype=dtype)
        data['x'] = self.positions[:, 0]
        data['y'] = self.positions[:, 1]
        data['z'] = self.positions[:, 2]
        
        if self.normals is not None:
            data['nx'] = self.normals[:, 0]
            data['ny'] = self.normals[:, 1]
            data['nz'] = self.normals[:, 2]
        
        if self.colors is not None:
            data['red'] = self.colors[:, 0]
            data['green'] = self.colors[:, 1]
            data['blue'] = self.colors[:, 2]
        
        if self.intensities is not None:
            data['intensity'] = self.intensities
        
        if self.labels is not None:
            data['label'] = self.labels
        
        # Write PLY
        vertex_element = PlyElement.describe(data, 'vertex')
        ply_data = PlyData([vertex_element], text=not binary)
        ply_data.write(str(output_path))
    
    @classmethod
    def load(cls, input_path: Union[str, Path]) -> 'PointCloud':
        """Load point cloud from PLY file."""
        from plyfile import PlyData
        
        ply_data = PlyData.read(str(input_path))
        vertex = ply_data['vertex']
        
        positions = np.vstack([
            vertex['x'], vertex['y'], vertex['z']
        ]).T.astype(np.float32)
        
        normals = None
        if 'nx' in vertex and 'ny' in vertex and 'nz' in vertex:
            normals = np.vstack([
                vertex['nx'], vertex['ny'], vertex['nz']
            ]).T.astype(np.float32)
        
        colors = None
        if 'red' in vertex and 'green' in vertex and 'blue' in vertex:
            colors = np.vstack([
                vertex['red'], vertex['green'], vertex['blue']
            ]).T.astype(np.uint8)
        
        intensities = None
        if 'intensity' in vertex:
            intensities = np.asarray(vertex['intensity']).astype(np.float32)
        
        labels = None
        if 'label' in vertex:
            labels = np.asarray(vertex['label']).astype(np.int32)
        
        return cls(
            positions=positions,
            normals=normals,
            colors=colors,
            intensities=intensities,
            labels=labels,
        )


class PointCloudGenerator:
    """
    Point Cloud Generator from meshes and volumes.
    
    Attributes:
        sampling_method: Sampling method (uniform, poisson_disk)
        num_points: Target number of points
        with_normals: Whether to compute normals
    """
    
    def __init__(
        self,
        sampling_method: str = "poisson_disk",
        num_points: int = 100000,
        with_normals: bool = True,
        density_factor: float = 1.0
    ):
        self.sampling_method = sampling_method.lower()
        self.num_points = num_points
        self.with_normals = with_normals
        self.density_factor = density_factor
    
    def sample_from_mesh(self, mesh, with_colors: bool = True) -> PointCloud:
        """
        Sample points from mesh surface.
        
        Args:
            mesh: MeshData or trimesh.Trimesh
            with_colors: Include vertex colors
            
        Returns:
            PointCloud with sampled points
        """
        import trimesh
        
        # Convert to trimesh if needed
        if hasattr(mesh, 'to_trimesh'):
            tm_mesh = mesh.to_trimesh()
        else:
            tm_mesh = mesh
        
        if self.sampling_method == "poisson_disk":
            # Poisson disk sampling (more uniform)
            try:
                points, face_indices = trimesh.sample.sample_surface_even(
                    tm_mesh, int(self.num_points * self.density_factor)
                )
            except Exception:
                # Fall back to uniform
                points, face_indices = trimesh.sample.sample_surface(
                    tm_mesh, int(self.num_points * self.density_factor)
                )
        else:
            # Uniform random sampling
            points, face_indices = trimesh.sample.sample_surface(
                tm_mesh, int(self.num_points * self.density_factor)
            )
        
        positions = points.astype(np.float32)
        
        # Compute normals from face normals
        normals = None
        if self.with_normals:
            normals = tm_mesh.face_normals[face_indices].astype(np.float32)
        
        # Sample colors (interpolated from vertices)
        colors = None
        if with_colors and hasattr(tm_mesh.visual, 'vertex_colors'):
            vertex_colors = np.asarray(tm_mesh.visual.vertex_colors)
            if len(vertex_colors) > 0:
                # Get face vertex colors and average
                face_verts = tm_mesh.faces[face_indices]
                colors = vertex_colors[face_verts].mean(axis=1).astype(np.uint8)
        
        return PointCloud(
            positions=positions,
            normals=normals,
            colors=colors,
        )
    
    def sample_from_volume(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        threshold: float = 0.5,
        include_intensities: bool = True
    ) -> PointCloud:
        """
        Sample points from volume interior.
        
        Args:
            volume: 3D numpy array
            spacing: Voxel spacing
            threshold: Value threshold for point inclusion
            include_intensities: Include intensity values
            
        Returns:
            PointCloud with sampled points
        """
        # Get above-threshold voxel positions
        indices = np.argwhere(volume > threshold)
        
        if len(indices) == 0:
            return PointCloud(positions=np.zeros((0, 3), dtype=np.float32))
        
        # Convert to physical coordinates
        positions = indices.astype(np.float32) * np.array(spacing)
        
        # Subsample if needed
        if len(positions) > self.num_points:
            indices_subsample = np.random.choice(
                len(positions), self.num_points, replace=False
            )
            positions = positions[indices_subsample]
            indices = indices[indices_subsample]
        
        # Get intensities
        intensities = None
        if include_intensities:
            intensities = volume[
                indices[:, 0], indices[:, 1], indices[:, 2]
            ].astype(np.float32)
        
        return PointCloud(
            positions=positions,
            intensities=intensities,
        )
    
    def sample_from_mask(
        self,
        mask: np.ndarray,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        surface_only: bool = True
    ) -> PointCloud:
        """
        Sample points from binary mask.
        
        Args:
            mask: 3D binary mask
            spacing: Voxel spacing
            surface_only: Sample only from surface voxels
            
        Returns:
            PointCloud with sampled points
        """
        from scipy import ndimage
        
        if surface_only:
            # Extract surface voxels using morphological operations
            eroded = ndimage.binary_erosion(mask)
            surface = mask & ~eroded
        else:
            surface = mask
        
        return self.sample_from_volume(surface, spacing, threshold=0.5)


def sample_from_mesh(
    mesh,
    num_points: int = 100000,
    method: str = "poisson_disk"
) -> PointCloud:
    """
    Convenience function for mesh sampling.
    
    Args:
        mesh: Input mesh
        num_points: Number of points to sample
        method: Sampling method
        
    Returns:
        PointCloud
    """
    generator = PointCloudGenerator(
        sampling_method=method,
        num_points=num_points
    )
    return generator.sample_from_mesh(mesh)


def sample_from_volume(
    volume: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    num_points: int = 100000,
    threshold: float = 0.5
) -> PointCloud:
    """
    Convenience function for volume sampling.
    
    Args:
        volume: 3D volume
        spacing: Voxel spacing
        num_points: Number of points
        threshold: Value threshold
        
    Returns:
        PointCloud
    """
    generator = PointCloudGenerator(num_points=num_points)
    return generator.sample_from_volume(volume, spacing, threshold)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        num_points = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
        
        print(f"Loading {input_path}...")
        
        if input_path.endswith('.ply') or input_path.endswith('.obj'):
            import trimesh
            mesh = trimesh.load(input_path)
            pcd = sample_from_mesh(mesh, num_points)
        else:
            pcd = PointCloud.load(input_path)
        
        print(f"Point cloud: {pcd.num_points} points")
        
        if pcd.num_points > num_points:
            pcd = pcd.subsample(num_points)
            print(f"Subsampled to {pcd.num_points} points")
        
        pcd.save(output_path)
        print(f"Saved to {output_path}")
    else:
        print("Usage: python point_cloud_generator.py <input.ply/obj> <output.ply> [num_points]")
