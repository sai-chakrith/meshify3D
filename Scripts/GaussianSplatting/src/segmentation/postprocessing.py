"""
Segmentation Postprocessing Module

Provides utilities for cleaning and refining segmentation masks.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import nibabel as nib
from scipy import ndimage
import cc3d  # connected-components-3d


class SegmentationPostprocessor:
    """
    Postprocessor for segmentation masks.
    
    Applies various cleanup operations to refine
    segmentation quality.
    
    Attributes:
        min_volume: Minimum component volume in voxels
        fill_holes: Whether to fill holes in masks
        max_hole_size: Maximum hole size to fill
        smooth_sigma: Gaussian smoothing sigma
    """
    
    def __init__(
        self,
        min_volume: int = 100,
        fill_holes: bool = True,
        max_hole_size: int = 1000,
        smooth_sigma: float = 0.5,
        closing_radius: int = 1,
        opening_radius: int = 1
    ):
        self.min_volume = min_volume
        self.fill_holes = fill_holes
        self.max_hole_size = max_hole_size
        self.smooth_sigma = smooth_sigma
        self.closing_radius = closing_radius
        self.opening_radius = opening_radius
    
    def process(
        self,
        mask: np.ndarray,
        keep_largest_n: int = 1
    ) -> np.ndarray:
        """
        Apply full postprocessing pipeline to mask.
        
        Args:
            mask: Binary segmentation mask
            keep_largest_n: Number of largest components to keep
            
        Returns:
            Cleaned mask
        """
        # Ensure binary
        mask = (mask > 0).astype(np.uint8)
        
        # Remove small components
        mask = self._remove_small_components(mask, keep_largest_n)
        
        # Morphological operations
        if self.closing_radius > 0:
            mask = self._morphological_closing(mask)
        
        if self.opening_radius > 0:
            mask = self._morphological_opening(mask)
        
        # Fill holes
        if self.fill_holes:
            mask = self._fill_holes(mask)
        
        # Smooth boundaries
        if self.smooth_sigma > 0:
            mask = self._smooth_boundaries(mask)
        
        return mask.astype(np.float32)
    
    def _remove_small_components(
        self,
        mask: np.ndarray,
        keep_largest_n: int = 1
    ) -> np.ndarray:
        """Remove small connected components."""
        # Find connected components
        labels, num_components = cc3d.connected_components(
            mask, connectivity=26, return_N=True
        )
        
        if num_components == 0:
            return mask
        
        # Get component sizes
        stats = cc3d.statistics(labels)
        component_sizes = stats['voxel_counts']
        
        # Sort by size (excluding background)
        sorted_indices = np.argsort(component_sizes[1:])[::-1] + 1
        
        # Keep largest N components
        new_mask = np.zeros_like(mask)
        for i in range(min(keep_largest_n, len(sorted_indices))):
            component_id = sorted_indices[i]
            if component_sizes[component_id] >= self.min_volume:
                new_mask[labels == component_id] = 1
        
        return new_mask
    
    def _morphological_closing(self, mask: np.ndarray) -> np.ndarray:
        """Apply morphological closing to fill small gaps."""
        struct = ndimage.generate_binary_structure(3, 1)
        struct = ndimage.iterate_structure(struct, self.closing_radius)
        
        return ndimage.binary_closing(mask, structure=struct).astype(np.uint8)
    
    def _morphological_opening(self, mask: np.ndarray) -> np.ndarray:
        """Apply morphological opening to remove small protrusions."""
        struct = ndimage.generate_binary_structure(3, 1)
        struct = ndimage.iterate_structure(struct, self.opening_radius)
        
        return ndimage.binary_opening(mask, structure=struct).astype(np.uint8)
    
    def _fill_holes(self, mask: np.ndarray) -> np.ndarray:
        """Fill holes in the mask."""
        # Invert mask
        inverted = 1 - mask
        
        # Find connected components in inverted mask
        labels, num_components = cc3d.connected_components(
            inverted.astype(np.uint8), connectivity=6, return_N=True
        )
        
        # Get component sizes
        stats = cc3d.statistics(labels)
        component_sizes = stats['voxel_counts']
        
        # Fill small holes (small components in inverted mask)
        filled = mask.copy()
        for i in range(1, num_components + 1):
            if component_sizes[i] <= self.max_hole_size:
                filled[labels == i] = 1
        
        return filled
    
    def _smooth_boundaries(self, mask: np.ndarray) -> np.ndarray:
        """Smooth mask boundaries using Gaussian filter."""
        # Apply Gaussian smoothing
        smoothed = ndimage.gaussian_filter(
            mask.astype(np.float32), 
            sigma=self.smooth_sigma
        )
        
        # Re-threshold
        return (smoothed > 0.5).astype(np.uint8)


def clean_segmentation(
    mask: np.ndarray,
    min_volume: int = 100,
    keep_largest_n: int = 1,
    fill_holes: bool = True
) -> np.ndarray:
    """
    Convenience function to clean a segmentation mask.
    
    Args:
        mask: Binary segmentation mask
        min_volume: Minimum component volume
        keep_largest_n: Number of largest components to keep
        fill_holes: Whether to fill holes
        
    Returns:
        Cleaned mask
    """
    processor = SegmentationPostprocessor(
        min_volume=min_volume,
        fill_holes=fill_holes
    )
    return processor.process(mask, keep_largest_n)


def extract_vertebrae(
    combined_mask: np.ndarray,
    method: str = "connected_components"
) -> Dict[str, np.ndarray]:
    """
    Extract individual vertebrae from combined mask.
    
    Args:
        combined_mask: Combined segmentation mask
        method: Extraction method (connected_components, watershed)
        
    Returns:
        Dictionary of vertebra_name -> mask
    """
    mask = (combined_mask > 0).astype(np.uint8)
    
    if method == "connected_components":
        # Find connected components
        labels, num_components = cc3d.connected_components(
            mask, connectivity=26, return_N=True
        )
        
        # Get component centroids for ordering
        stats = cc3d.statistics(labels)
        centroids = stats['centroids']
        
        # Sort by z-coordinate (assuming superior-inferior axis)
        sorted_indices = np.argsort([c[0] for c in centroids[1:]])
        
        vertebrae = {}
        for i, idx in enumerate(sorted_indices):
            component_id = idx + 1
            component_mask = (labels == component_id).astype(np.float32)
            
            if component_mask.sum() > 100:  # Minimum size
                # Name based on position (C1, C2, etc.)
                vertebrae[f"vertebra_{i+1}"] = component_mask
        
        return vertebrae
    
    else:
        raise ValueError(f"Unknown method: {method}")


def fill_holes(
    mask: np.ndarray,
    max_hole_size: int = 1000
) -> np.ndarray:
    """
    Fill holes in a segmentation mask.
    
    Args:
        mask: Binary segmentation mask
        max_hole_size: Maximum hole size to fill in voxels
        
    Returns:
        Mask with holes filled
    """
    processor = SegmentationPostprocessor(
        fill_holes=True,
        max_hole_size=max_hole_size,
        closing_radius=0,
        opening_radius=0,
        smooth_sigma=0
    )
    return processor._fill_holes((mask > 0).astype(np.uint8)).astype(np.float32)


def remove_small_components(
    mask: np.ndarray,
    min_volume: int = 100,
    keep_largest_n: int = 1
) -> np.ndarray:
    """
    Remove small connected components from mask.
    
    Args:
        mask: Binary segmentation mask
        min_volume: Minimum component volume in voxels
        keep_largest_n: Number of largest components to keep
        
    Returns:
        Cleaned mask
    """
    processor = SegmentationPostprocessor(
        min_volume=min_volume,
        fill_holes=False,
        closing_radius=0,
        opening_radius=0,
        smooth_sigma=0
    )
    return processor._remove_small_components(
        (mask > 0).astype(np.uint8),
        keep_largest_n
    ).astype(np.float32)


def refine_vertebra_boundaries(
    mask: np.ndarray,
    ct_volume: np.ndarray,
    bone_threshold: float = 200
) -> np.ndarray:
    """
    Refine vertebra boundaries using CT intensity.
    
    Args:
        mask: Binary segmentation mask
        ct_volume: CT volume in Hounsfield Units
        bone_threshold: HU threshold for bone
        
    Returns:
        Refined mask
    """
    # Create bone mask from CT
    bone_mask = ct_volume > bone_threshold
    
    # Intersect with segmentation mask
    refined = np.logical_and(mask > 0, bone_mask).astype(np.float32)
    
    # Clean up
    refined = clean_segmentation(refined, min_volume=50)
    
    return refined


def compute_mask_statistics(
    mask: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> Dict:
    """
    Compute statistics for a segmentation mask.
    
    Args:
        mask: Binary segmentation mask
        spacing: Voxel spacing in mm
        
    Returns:
        Dictionary with statistics
    """
    binary_mask = mask > 0
    voxel_volume = np.prod(spacing)
    
    # Basic statistics
    stats = {
        'voxel_count': int(binary_mask.sum()),
        'volume_mm3': float(binary_mask.sum() * voxel_volume),
        'volume_ml': float(binary_mask.sum() * voxel_volume / 1000),
    }
    
    # Bounding box
    z_indices = np.where(binary_mask.any(axis=(1, 2)))[0]
    y_indices = np.where(binary_mask.any(axis=(0, 2)))[0]
    x_indices = np.where(binary_mask.any(axis=(0, 1)))[0]
    
    if len(z_indices) > 0:
        stats['bounding_box'] = {
            'z': (int(z_indices.min()), int(z_indices.max())),
            'y': (int(y_indices.min()), int(y_indices.max())),
            'x': (int(x_indices.min()), int(x_indices.max())),
        }
        
        # Dimensions in mm
        stats['dimensions_mm'] = (
            float((z_indices.max() - z_indices.min() + 1) * spacing[0]),
            float((y_indices.max() - y_indices.min() + 1) * spacing[1]),
            float((x_indices.max() - x_indices.min() + 1) * spacing[2]),
        )
        
        # Centroid
        stats['centroid_voxel'] = tuple(
            float(np.mean(np.where(binary_mask)[i])) for i in range(3)
        )
    
    return stats


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        
        print(f"Loading {input_path}...")
        nii = nib.load(input_path)
        mask = nii.get_fdata()
        
        print(f"Input shape: {mask.shape}")
        print(f"Input voxels: {(mask > 0).sum()}")
        
        # Process
        processor = SegmentationPostprocessor()
        cleaned = processor.process(mask)
        
        print(f"Output voxels: {(cleaned > 0).sum()}")
        
        # Save
        out_nii = nib.Nifti1Image(cleaned, nii.affine)
        nib.save(out_nii, output_path)
        print(f"Saved to {output_path}")
        
    else:
        print("Usage: python postprocessing.py <input_mask.nii.gz> <output_mask.nii.gz>")
