"""
Segmentation Module for Cervical Spine CT Pipeline

This module handles vertebrae segmentation using pretrained models:
- TotalSegmentator integration for anatomical segmentation
- Postprocessing utilities for mask refinement
- Vertebrae labeling and extraction
"""

from .vertebrae_segmentor import (
    VertebraeSegmentor,
    segment_vertebrae,
    segment_with_totalsegmentator
)
from .postprocessing import (
    SegmentationPostprocessor,
    clean_segmentation,
    extract_vertebrae,
    fill_holes,
    remove_small_components
)

__all__ = [
    # Segmentation
    "VertebraeSegmentor",
    "segment_vertebrae",
    "segment_with_totalsegmentator",
    # Postprocessing
    "SegmentationPostprocessor",
    "clean_segmentation",
    "extract_vertebrae",
    "fill_holes",
    "remove_small_components",
]
