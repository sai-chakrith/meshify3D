"""
Feature Extraction Module

Computes local geometric and intensity features for point clouds.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


class FeatureExtractor:
    """
    Feature Extractor for Point Clouds.
    
    Computes local geometric features for each point including:
    - Curvature (surface variation)
    - Planarity
    - Sphericity
    - Linearity
    - Omnivariance
    - Eigenvector features
    
    Attributes:
        radius: Radius for neighbor search
        k_neighbors: Number of neighbors for k-NN
        use_radius: Use radius search instead of k-NN
    """
    
    def __init__(
        self,
        radius: float = 5.0,
        k_neighbors: int = 30,
        use_radius: bool = False,
        normalize_features: bool = True
    ):
        self.radius = radius
        self.k_neighbors = k_neighbors
        self.use_radius = use_radius
        self.normalize_features = normalize_features
    
    def extract_features(
        self,
        positions: np.ndarray,
        normals: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Extract geometric features for all points.
        
        Args:
            positions: (N, 3) point positions
            normals: Optional (N, 3) point normals
            
        Returns:
            (N, D) feature vectors
        """
        from scipy.spatial import KDTree
        
        N = len(positions)
        
        # Build KD-tree
        tree = KDTree(positions)
        
        # Feature containers
        curvature = np.zeros(N, dtype=np.float32)
        planarity = np.zeros(N, dtype=np.float32)
        sphericity = np.zeros(N, dtype=np.float32)
        linearity = np.zeros(N, dtype=np.float32)
        omnivariance = np.zeros(N, dtype=np.float32)
        anisotropy = np.zeros(N, dtype=np.float32)
        
        # Compute features for each point
        for i in range(N):
            if self.use_radius:
                neighbors = tree.query_ball_point(positions[i], self.radius)
                neighbors = np.array(neighbors)
            else:
                _, neighbors = tree.query(positions[i], k=self.k_neighbors)
            
            if len(neighbors) < 3:
                continue
            
            # Get neighbor positions
            neighbor_pos = positions[neighbors]
            
            # Compute covariance matrix
            centroid = neighbor_pos.mean(axis=0)
            centered = neighbor_pos - centroid
            cov = np.dot(centered.T, centered) / len(neighbors)
            
            # Eigenvalue decomposition
            try:
                eigenvalues = np.linalg.eigvalsh(cov)
                eigenvalues = np.sort(eigenvalues)[::-1]  # λ1 >= λ2 >= λ3
                eigenvalues = np.maximum(eigenvalues, 1e-10)
                
                λ1, λ2, λ3 = eigenvalues
                λsum = λ1 + λ2 + λ3
                
                # Compute geometric features
                curvature[i] = λ3 / λsum
                planarity[i] = (λ2 - λ3) / λ1
                sphericity[i] = λ3 / λ1
                linearity[i] = (λ1 - λ2) / λ1
                omnivariance[i] = (λ1 * λ2 * λ3) ** (1/3)
                anisotropy[i] = (λ1 - λ3) / λ1
                
            except np.linalg.LinAlgError:
                continue
        
        # Stack features
        features = np.column_stack([
            curvature,
            planarity,
            sphericity,
            linearity,
            omnivariance,
            anisotropy,
        ])
        
        # Normalize
        if self.normalize_features:
            features = self._normalize(features)
        
        return features.astype(np.float32)
    
    def _normalize(self, features: np.ndarray) -> np.ndarray:
        """Normalize features to 0-1 range."""
        for i in range(features.shape[1]):
            col = features[:, i]
            col_min, col_max = col.min(), col.max()
            if col_max > col_min:
                features[:, i] = (col - col_min) / (col_max - col_min)
        return features
    
    def compute_local_density(
        self,
        positions: np.ndarray,
        radius: Optional[float] = None
    ) -> np.ndarray:
        """
        Compute local point density.
        
        Args:
            positions: (N, 3) point positions
            radius: Search radius
            
        Returns:
            (N,) density values
        """
        from scipy.spatial import KDTree
        
        if radius is None:
            radius = self.radius
        
        tree = KDTree(positions)
        density = np.zeros(len(positions), dtype=np.float32)
        
        for i in range(len(positions)):
            neighbors = tree.query_ball_point(positions[i], radius)
            density[i] = len(neighbors) / (4/3 * np.pi * radius**3)
        
        return density


def compute_local_features(
    positions: np.ndarray,
    k_neighbors: int = 30
) -> np.ndarray:
    """
    Convenience function for feature extraction.
    
    Args:
        positions: (N, 3) point positions
        k_neighbors: Number of neighbors
        
    Returns:
        (N, D) feature vectors
    """
    extractor = FeatureExtractor(k_neighbors=k_neighbors)
    return extractor.extract_features(positions)


def compute_intensity_features(
    intensities: np.ndarray,
    positions: np.ndarray,
    k_neighbors: int = 30
) -> np.ndarray:
    """
    Compute intensity-based features.
    
    Args:
        intensities: (N,) intensity values
        positions: (N, 3) point positions
        k_neighbors: Number of neighbors
        
    Returns:
        (N, D) intensity feature vectors
    """
    from scipy.spatial import KDTree
    
    N = len(positions)
    tree = KDTree(positions)
    
    # Feature containers
    intensity_mean = np.zeros(N, dtype=np.float32)
    intensity_std = np.zeros(N, dtype=np.float32)
    intensity_contrast = np.zeros(N, dtype=np.float32)
    intensity_gradient = np.zeros(N, dtype=np.float32)
    
    for i in range(N):
        _, neighbors = tree.query(positions[i], k=k_neighbors)
        neighbor_intensities = intensities[neighbors]
        
        intensity_mean[i] = neighbor_intensities.mean()
        intensity_std[i] = neighbor_intensities.std()
        intensity_contrast[i] = abs(intensities[i] - intensity_mean[i])
        
        # Gradient magnitude
        neighbor_pos = positions[neighbors]
        if len(neighbors) >= 3:
            try:
                # Fit plane for gradient estimation
                A = np.column_stack([neighbor_pos, np.ones(len(neighbors))])
                coeffs, _, _, _ = np.linalg.lstsq(A, neighbor_intensities, rcond=None)
                intensity_gradient[i] = np.linalg.norm(coeffs[:3])
            except np.linalg.LinAlgError:
                intensity_gradient[i] = 0
    
    features = np.column_stack([
        intensity_mean,
        intensity_std,
        intensity_contrast,
        intensity_gradient,
    ])
    
    # Normalize
    for i in range(features.shape[1]):
        col = features[:, i]
        col_min, col_max = col.min(), col.max()
        if col_max > col_min:
            features[:, i] = (col - col_min) / (col_max - col_min)
    
    return features.astype(np.float32)


def compute_normal_variation(
    normals: np.ndarray,
    positions: np.ndarray,
    k_neighbors: int = 30
) -> np.ndarray:
    """
    Compute normal vector variation (proxy for surface roughness).
    
    Args:
        normals: (N, 3) point normals
        positions: (N, 3) point positions
        k_neighbors: Number of neighbors
        
    Returns:
        (N,) normal variation values
    """
    from scipy.spatial import KDTree
    
    N = len(positions)
    tree = KDTree(positions)
    variation = np.zeros(N, dtype=np.float32)
    
    for i in range(N):
        _, neighbors = tree.query(positions[i], k=k_neighbors)
        neighbor_normals = normals[neighbors]
        
        # Compute mean normal
        mean_normal = neighbor_normals.mean(axis=0)
        mean_normal = mean_normal / (np.linalg.norm(mean_normal) + 1e-10)
        
        # Variation as deviation from mean
        dots = np.abs(np.dot(neighbor_normals, mean_normal))
        variation[i] = 1 - dots.mean()
    
    return variation


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 2:
        from .point_cloud_generator import PointCloud
        
        input_path = sys.argv[1]
        
        print(f"Loading {input_path}...")
        pcd = PointCloud.load(input_path)
        
        print(f"Computing features for {pcd.num_points} points...")
        features = compute_local_features(pcd.positions)
        
        print(f"Feature shape: {features.shape}")
        print(f"Feature ranges:")
        feature_names = ['curvature', 'planarity', 'sphericity', 'linearity', 'omnivariance', 'anisotropy']
        for i, name in enumerate(feature_names):
            print(f"  {name}: [{features[:, i].min():.4f}, {features[:, i].max():.4f}]")
    else:
        print("Usage: python feature_extraction.py <input.ply>")
