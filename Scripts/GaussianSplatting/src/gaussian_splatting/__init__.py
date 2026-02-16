"""
Gaussian Splatting Module for Cervical Spine CT Pipeline

This module handles 3D Gaussian Splatting training and rendering:
- Synthetic view generation from meshes
- Gaussian Splatting training
- Rendering and visualization
"""

from .view_generator import (
    ViewGenerator,
    CameraParameters,
    render_multi_view,
    generate_orbit_views
)
from .gsplat_trainer import (
    GaussianSplattingTrainer,
    TrainingConfig,
    train_gaussians
)
from .renderer import (
    GaussianRenderer,
    render_view,
    render_video
)

__all__ = [
    # View Generation
    "ViewGenerator",
    "CameraParameters",
    "render_multi_view",
    "generate_orbit_views",
    # Training
    "GaussianSplattingTrainer",
    "TrainingConfig",
    "train_gaussians",
    # Rendering
    "GaussianRenderer",
    "render_view",
    "render_video",
]
