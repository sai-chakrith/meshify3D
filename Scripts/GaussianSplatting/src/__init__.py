"""
Gaussian Splatting Cervical Spine CT Pipeline

A comprehensive end-to-end pipeline for processing RSNA Cervical Spine CT scans
and generating high-quality 3D Gaussian Splat visualizations with fracture detection.

Modules:
    - preprocessing: DICOM loading, conversion, and normalization
    - segmentation: Vertebrae segmentation and postprocessing
    - fracture_detection: Pretrained fracture detection and localization
    - mesh_generation: Marching cubes and mesh processing
    - point_cloud: Surface sampling and feature extraction
    - gaussian_splatting: 3D Gaussian Splat training and rendering
    - visualization: Interactive 3D visualization tools

Author: Your Name
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from . import preprocessing
from . import segmentation
from . import fracture_detection
from . import mesh_generation
from . import point_cloud
from . import gaussian_splatting
from . import visualization

__all__ = [
    "preprocessing",
    "segmentation",
    "fracture_detection",
    "mesh_generation",
    "point_cloud",
    "gaussian_splatting",
    "visualization",
]
