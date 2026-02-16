"""
Point Cloud Module for Gaussian Splatting Pipeline

This module handles point cloud generation and processing
for Gaussian Splatting initialization:
- Surface sampling from meshes
- Feature extraction
- Gaussian initialization parameters
"""

from .point_cloud_generator import (
    PointCloud,
    PointCloudGenerator,
    sample_from_mesh,
    sample_from_volume
)
from .feature_extraction import (
    FeatureExtractor,
    compute_local_features,
    compute_intensity_features
)
from .gaussian_init import (
    GaussianInitializer,
    initialize_gaussians,
    estimate_initial_scales
)

__all__ = [
    # Point Cloud
    "PointCloud",
    "PointCloudGenerator",
    "sample_from_mesh",
    "sample_from_volume",
    # Features
    "FeatureExtractor",
    "compute_local_features",
    "compute_intensity_features",
    # Gaussian Init
    "GaussianInitializer",
    "initialize_gaussians",
    "estimate_initial_scales",
]
