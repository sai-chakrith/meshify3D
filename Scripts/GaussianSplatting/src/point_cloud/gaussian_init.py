"""
Gaussian Initialization Module

Provides initialization for 3D Gaussian Splatting parameters.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .point_cloud_generator import PointCloud


@dataclass
class GaussianParameters:
    """Container for 3D Gaussian Splatting parameters."""
    positions: np.ndarray      # (N, 3) Gaussian centers
    scales: np.ndarray         # (N, 3) Gaussian scales (log-space)
    rotations: np.ndarray      # (N, 4) Quaternion rotations
    opacities: np.ndarray      # (N,) Opacity values (logit-space)
    features_dc: np.ndarray    # (N, 3) DC spherical harmonic coefficients
    features_rest: np.ndarray  # (N, (SH_degree+1)^2-1, 3) Higher order SH
    
    @property
    def num_gaussians(self) -> int:
        return len(self.positions)
    
    def to_dict(self) -> Dict[str, np.ndarray]:
        """Convert to dictionary."""
        return {
            'positions': self.positions,
            'scales': self.scales,
            'rotations': self.rotations,
            'opacities': self.opacities,
            'features_dc': self.features_dc,
            'features_rest': self.features_rest,
        }
    
    def save(self, output_path: Union[str, Path]):
        """Save Gaussian parameters to numpy file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(output_path), **self.to_dict())
    
    @classmethod
    def load(cls, input_path: Union[str, Path]) -> 'GaussianParameters':
        """Load Gaussian parameters from numpy file."""
        data = np.load(str(input_path))
        return cls(
            positions=data['positions'],
            scales=data['scales'],
            rotations=data['rotations'],
            opacities=data['opacities'],
            features_dc=data['features_dc'],
            features_rest=data['features_rest'],
        )
    
    def to_ply(self, output_path: Union[str, Path]):
        """Export to PLY format compatible with Gaussian Splatting viewers."""
        from plyfile import PlyData, PlyElement
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        N = self.num_gaussians
        
        # Build dtype for PLY
        dtype = [
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),  # Position
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),  # Normal (unused but required)
        ]
        
        # Spherical harmonics
        num_sh = self.features_rest.shape[1] + 1
        for i in range(3):
            dtype.append((f'f_dc_{i}', 'f4'))
        for i in range(num_sh - 1):
            for j in range(3):
                dtype.append((f'f_rest_{i * 3 + j}', 'f4'))
        
        # Opacity
        dtype.append(('opacity', 'f4'))
        
        # Scales
        for i in range(3):
            dtype.append((f'scale_{i}', 'f4'))
        
        # Rotation
        for i in range(4):
            dtype.append((f'rot_{i}', 'f4'))
        
        # Create structured array
        data = np.empty(N, dtype=dtype)
        
        # Fill position
        data['x'] = self.positions[:, 0]
        data['y'] = self.positions[:, 1]
        data['z'] = self.positions[:, 2]
        
        # Fill normals (placeholder)
        data['nx'] = 0
        data['ny'] = 0
        data['nz'] = 0
        
        # Fill SH coefficients
        for i in range(3):
            data[f'f_dc_{i}'] = self.features_dc[:, i]
        for i in range(num_sh - 1):
            for j in range(3):
                data[f'f_rest_{i * 3 + j}'] = self.features_rest[:, i, j]
        
        # Fill opacity
        data['opacity'] = self.opacities
        
        # Fill scales
        for i in range(3):
            data[f'scale_{i}'] = self.scales[:, i]
        
        # Fill rotation
        for i in range(4):
            data[f'rot_{i}'] = self.rotations[:, i]
        
        # Write PLY
        vertex = PlyElement.describe(data, 'vertex')
        ply_data = PlyData([vertex], text=False)
        ply_data.write(str(output_path))


class GaussianInitializer:
    """
    Gaussian Splatting Parameter Initializer.
    
    Initializes 3D Gaussian parameters from point clouds
    using various strategies for scale, opacity, and color.
    
    Attributes:
        sh_degree: Spherical harmonics degree
        initial_opacity: Initial opacity value
        scale_method: Scale estimation method
        color_from_points: Use point cloud colors
    """
    
    def __init__(
        self,
        sh_degree: int = 3,
        initial_opacity: float = 0.8,
        scale_method: str = "neighbor",
        scale_factor: float = 1.0,
        color_from_points: bool = True,
        random_rotation: bool = False
    ):
        self.sh_degree = sh_degree
        self.initial_opacity = initial_opacity
        self.scale_method = scale_method.lower()
        self.scale_factor = scale_factor
        self.color_from_points = color_from_points
        self.random_rotation = random_rotation
    
    def initialize(self, point_cloud: PointCloud) -> GaussianParameters:
        """
        Initialize Gaussian parameters from point cloud.
        
        Args:
            point_cloud: Input PointCloud with positions and optional colors
            
        Returns:
            GaussianParameters for Gaussian Splatting
        """
        N = point_cloud.num_points
        
        # Positions (direct copy)
        positions = point_cloud.positions.astype(np.float32)
        
        # Scales (log-space)
        scales = self._estimate_scales(point_cloud)
        scales = np.log(scales + 1e-7).astype(np.float32)
        
        # Rotations (quaternions, identity or random)
        rotations = self._initialize_rotations(N)
        
        # Opacities (inverse sigmoid)
        opacities = self._inverse_sigmoid(
            np.full(N, self.initial_opacity, dtype=np.float32)
        )
        
        # Color features (DC spherical harmonics)
        features_dc, features_rest = self._initialize_colors(point_cloud)
        
        return GaussianParameters(
            positions=positions,
            scales=scales,
            rotations=rotations,
            opacities=opacities,
            features_dc=features_dc,
            features_rest=features_rest,
        )
    
    def _estimate_scales(self, point_cloud: PointCloud) -> np.ndarray:
        """Estimate initial scales based on local point density."""
        positions = point_cloud.positions
        N = len(positions)
        
        if self.scale_method == "neighbor":
            # Use distance to nearest neighbor
            from scipy.spatial import KDTree
            tree = KDTree(positions)
            
            # Query 4 nearest neighbors (including self)
            distances, _ = tree.query(positions, k=4)
            
            # Use mean distance to 3 nearest neighbors
            scales = np.mean(distances[:, 1:4], axis=1) * self.scale_factor
            scales = np.clip(scales, 0.0001, 1.0)
            
            # Isotropic scales
            scales = np.column_stack([scales, scales, scales])
            
        elif self.scale_method == "constant":
            # Use constant scale
            scale_value = 0.01 * self.scale_factor
            scales = np.full((N, 3), scale_value, dtype=np.float32)
            
        elif self.scale_method == "curvature":
            # Adaptive scale based on curvature
            from .feature_extraction import FeatureExtractor
            
            extractor = FeatureExtractor()
            features = extractor.extract_features(positions)
            curvature = features[:, 0]  # First feature is curvature
            
            # Smaller scale at high curvature
            base_scale = estimate_initial_scales(positions)
            scale_mod = 1.0 / (1.0 + curvature * 2)
            scales = base_scale * scale_mod[:, np.newaxis] * self.scale_factor
            
        else:
            # Default: estimate from point distribution
            scales = estimate_initial_scales(positions) * self.scale_factor
            scales = np.column_stack([scales, scales, scales])
        
        return scales.astype(np.float32)
    
    def _initialize_rotations(self, N: int) -> np.ndarray:
        """Initialize rotation quaternions."""
        if self.random_rotation:
            # Random rotations
            q = np.random.randn(N, 4).astype(np.float32)
            q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-10)
        else:
            # Identity rotations [w, x, y, z]
            q = np.zeros((N, 4), dtype=np.float32)
            q[:, 0] = 1.0  # w = 1
        
        return q
    
    def _initialize_colors(
        self, point_cloud: PointCloud
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Initialize spherical harmonic color coefficients."""
        N = point_cloud.num_points
        
        # DC component (0th order SH)
        if self.color_from_points and point_cloud.colors is not None:
            colors = point_cloud.colors[:, :3].astype(np.float32)
            if colors.max() > 1:
                colors = colors / 255.0
            
            # Convert to SH DC coefficients
            # SH0 = 0.28209479177387814 * color / sqrt(4*pi)
            C0 = 0.28209479177387814
            features_dc = colors / C0
        else:
            # Gray default
            features_dc = np.full((N, 3), 0.5 / 0.28209479177387814, dtype=np.float32)
        
        # Higher order SH (initialized to zero)
        num_rest = (self.sh_degree + 1) ** 2 - 1
        features_rest = np.zeros((N, num_rest, 3), dtype=np.float32)
        
        return features_dc, features_rest
    
    @staticmethod
    def _inverse_sigmoid(x: np.ndarray) -> np.ndarray:
        """Compute inverse sigmoid (logit function)."""
        x = np.clip(x, 1e-6, 1 - 1e-6)
        return np.log(x / (1 - x))


def initialize_gaussians(
    point_cloud: PointCloud,
    sh_degree: int = 3,
    initial_opacity: float = 0.8
) -> GaussianParameters:
    """
    Convenience function for Gaussian initialization.
    
    Args:
        point_cloud: Input point cloud
        sh_degree: Spherical harmonics degree
        initial_opacity: Initial opacity value
        
    Returns:
        GaussianParameters
    """
    initializer = GaussianInitializer(
        sh_degree=sh_degree,
        initial_opacity=initial_opacity
    )
    return initializer.initialize(point_cloud)


def estimate_initial_scales(
    positions: np.ndarray,
    k: int = 3,
    percentile: float = 50.0
) -> np.ndarray:
    """
    Estimate initial scales from point distribution.
    
    Args:
        positions: (N, 3) point positions
        k: Number of neighbors for density estimation
        percentile: Percentile of distances to use
        
    Returns:
        (N,) scale values
    """
    from scipy.spatial import KDTree
    
    tree = KDTree(positions)
    distances, _ = tree.query(positions, k=k + 1)
    
    # Use k-th neighbor distance
    scales = np.percentile(distances[:, 1:k+1], percentile, axis=1)
    
    return scales.astype(np.float32)


def create_gaussians_from_mesh(
    mesh,
    num_points: int = 100000,
    sh_degree: int = 3
) -> GaussianParameters:
    """
    Create Gaussian parameters directly from mesh.
    
    Args:
        mesh: Input mesh (MeshData or trimesh)
        num_points: Number of Gaussians to create
        sh_degree: Spherical harmonics degree
        
    Returns:
        GaussianParameters
    """
    from .point_cloud_generator import PointCloudGenerator
    
    generator = PointCloudGenerator(num_points=num_points)
    point_cloud = generator.sample_from_mesh(mesh)
    
    return initialize_gaussians(point_cloud, sh_degree)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        
        print(f"Loading point cloud from {input_path}...")
        pcd = PointCloud.load(input_path)
        
        print(f"Initializing {pcd.num_points} Gaussians...")
        params = initialize_gaussians(pcd)
        
        print(f"Gaussian parameters:")
        print(f"  Positions: {params.positions.shape}")
        print(f"  Scales: {params.scales.shape}")
        print(f"  Rotations: {params.rotations.shape}")
        print(f"  Opacities: {params.opacities.shape}")
        print(f"  SH DC: {params.features_dc.shape}")
        print(f"  SH Rest: {params.features_rest.shape}")
        
        if output_path.endswith('.ply'):
            params.to_ply(output_path)
        else:
            params.save(output_path)
        
        print(f"Saved to {output_path}")
    else:
        print("Usage: python gaussian_init.py <input.ply> <output.ply/.npz>")
