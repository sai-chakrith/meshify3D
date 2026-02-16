"""
Fracture Localizer Module

Provides spatial localization and heatmap generation
for detected fractures.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import nibabel as nib
from scipy import ndimage


class FractureLocalizer:
    """
    Fracture Localizer for spatial localization.
    
    Generates fracture heatmaps and localizes fracture
    regions within vertebrae.
    
    Attributes:
        sigma: Gaussian sigma for heatmap smoothing
        threshold: Threshold for fracture regions
        intensity_weight: Weight for intensity-based features
        gradient_weight: Weight for gradient-based features
    """
    
    def __init__(
        self,
        sigma: float = 2.0,
        threshold: float = 0.3,
        intensity_weight: float = 0.4,
        gradient_weight: float = 0.6
    ):
        self.sigma = sigma
        self.threshold = threshold
        self.intensity_weight = intensity_weight
        self.gradient_weight = gradient_weight
    
    def localize(
        self,
        ct_volume: np.ndarray,
        vertebra_mask: np.ndarray,
        fracture_probability: float,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> np.ndarray:
        """
        Localize fracture regions within a vertebra.
        
        Args:
            ct_volume: CT volume in Hounsfield Units
            vertebra_mask: Binary mask for the vertebra
            fracture_probability: Overall fracture probability
            spacing: Voxel spacing in mm
            
        Returns:
            Heatmap of fracture likelihood (0-1)
        """
        if fracture_probability < self.threshold:
            # Low probability - return empty heatmap
            return np.zeros_like(vertebra_mask, dtype=np.float32)
        
        # Compute intensity-based features
        intensity_map = self._compute_intensity_features(
            ct_volume, vertebra_mask
        )
        
        # Compute gradient-based features
        gradient_map = self._compute_gradient_features(
            ct_volume, vertebra_mask, spacing
        )
        
        # Combine features
        heatmap = (
            self.intensity_weight * intensity_map +
            self.gradient_weight * gradient_map
        )
        
        # Scale by fracture probability
        heatmap = heatmap * fracture_probability
        
        # Apply mask
        heatmap = heatmap * (vertebra_mask > 0)
        
        # Smooth
        heatmap = ndimage.gaussian_filter(heatmap, sigma=self.sigma)
        
        # Normalize to 0-1
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        
        return heatmap.astype(np.float32)
    
    def _compute_intensity_features(
        self,
        ct_volume: np.ndarray,
        vertebra_mask: np.ndarray
    ) -> np.ndarray:
        """Compute intensity-based fracture features."""
        # Get vertebra statistics
        vertebra_values = ct_volume[vertebra_mask > 0]
        
        if len(vertebra_values) == 0:
            return np.zeros_like(vertebra_mask, dtype=np.float32)
        
        mean_hu = vertebra_values.mean()
        std_hu = vertebra_values.std()
        
        # Low intensity regions (potential fractures, fluid, etc.)
        low_intensity = np.zeros_like(ct_volume, dtype=np.float32)
        low_threshold = mean_hu - 1.5 * std_hu
        low_intensity[ct_volume < low_threshold] = 1.0
        
        # Very low intensity (potential gaps)
        very_low = np.zeros_like(ct_volume, dtype=np.float32)
        very_low[ct_volume < 0] = 1.0
        
        # Combine
        intensity_map = 0.7 * low_intensity + 0.3 * very_low
        
        # Apply mask
        intensity_map = intensity_map * (vertebra_mask > 0)
        
        return intensity_map
    
    def _compute_gradient_features(
        self,
        ct_volume: np.ndarray,
        vertebra_mask: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> np.ndarray:
        """Compute gradient-based fracture features."""
        # Compute gradient within vertebra
        masked_volume = ct_volume * (vertebra_mask > 0)
        
        # Gradient in each direction
        gradients = np.gradient(masked_volume, *spacing)
        gradient_mag = np.sqrt(sum(g**2 for g in gradients))
        
        # Get gradient statistics within vertebra
        vertebra_gradients = gradient_mag[vertebra_mask > 0]
        
        if len(vertebra_gradients) == 0:
            return np.zeros_like(vertebra_mask, dtype=np.float32)
        
        # High gradient regions indicate edges/discontinuities
        gradient_threshold = np.percentile(vertebra_gradients, 75)
        high_gradient = (gradient_mag > gradient_threshold).astype(np.float32)
        
        # Weight by gradient magnitude
        gradient_map = gradient_mag / (gradient_mag.max() + 1e-8)
        gradient_map = gradient_map * high_gradient
        
        # Apply mask
        gradient_map = gradient_map * (vertebra_mask > 0)
        
        return gradient_map
    
    def generate_3d_heatmap(
        self,
        ct_volume: np.ndarray,
        vertebrae_masks: Dict[str, np.ndarray],
        fracture_probabilities: Dict[str, float],
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> np.ndarray:
        """
        Generate combined 3D fracture heatmap for all vertebrae.
        
        Args:
            ct_volume: CT volume in Hounsfield Units
            vertebrae_masks: Dictionary of vertebra masks
            fracture_probabilities: Dictionary of fracture probabilities
            spacing: Voxel spacing in mm
            
        Returns:
            Combined 3D heatmap
        """
        combined_heatmap = np.zeros_like(ct_volume, dtype=np.float32)
        
        for name, mask in vertebrae_masks.items():
            prob = fracture_probabilities.get(name, 0.0)
            
            if prob > 0:
                heatmap = self.localize(ct_volume, mask, prob, spacing)
                combined_heatmap = np.maximum(combined_heatmap, heatmap)
        
        return combined_heatmap


def localize_fractures(
    ct_volume: np.ndarray,
    vertebrae_masks: Dict[str, np.ndarray],
    fracture_probabilities: Dict[str, float],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> Dict[str, np.ndarray]:
    """
    Convenience function for fracture localization.
    
    Args:
        ct_volume: CT volume in Hounsfield Units
        vertebrae_masks: Dictionary of vertebra masks
        fracture_probabilities: Dictionary of fracture probabilities
        spacing: Voxel spacing in mm
        
    Returns:
        Dictionary of vertebra_name -> heatmap
    """
    localizer = FractureLocalizer()
    
    heatmaps = {}
    for name, mask in vertebrae_masks.items():
        prob = fracture_probabilities.get(name, 0.0)
        heatmap = localizer.localize(ct_volume, mask, prob, spacing)
        heatmaps[name] = heatmap
    
    return heatmaps


def generate_fracture_heatmap(
    ct_volume: np.ndarray,
    vertebrae_masks: Dict[str, np.ndarray],
    fracture_probabilities: Dict[str, float],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    output_path: Optional[Union[str, Path]] = None,
    affine: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Generate and optionally save a combined fracture heatmap.
    
    Args:
        ct_volume: CT volume in Hounsfield Units
        vertebrae_masks: Dictionary of vertebra masks
        fracture_probabilities: Dictionary of fracture probabilities
        spacing: Voxel spacing in mm
        output_path: Optional path to save heatmap
        affine: Affine matrix for NIfTI output
        
    Returns:
        Combined 3D heatmap
    """
    localizer = FractureLocalizer()
    
    heatmap = localizer.generate_3d_heatmap(
        ct_volume,
        vertebrae_masks,
        fracture_probabilities,
        spacing
    )
    
    if output_path is not None:
        if affine is None:
            affine = np.diag([spacing[2], spacing[1], spacing[0], 1])
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        nii = nib.Nifti1Image(heatmap, affine)
        nib.save(nii, str(output_path))
        print(f"Saved fracture heatmap to {output_path}")
    
    return heatmap


def extract_fracture_regions(
    heatmap: np.ndarray,
    threshold: float = 0.5,
    min_size: int = 10
) -> List[Dict]:
    """
    Extract discrete fracture regions from heatmap.
    
    Args:
        heatmap: Fracture heatmap (0-1)
        threshold: Threshold for binary mask
        min_size: Minimum region size in voxels
        
    Returns:
        List of region dictionaries with centroid, size, max_value
    """
    # Threshold heatmap
    binary = heatmap > threshold
    
    # Find connected components
    labeled, num_features = ndimage.label(binary)
    
    regions = []
    for i in range(1, num_features + 1):
        region_mask = labeled == i
        size = region_mask.sum()
        
        if size >= min_size:
            # Compute centroid
            centroid = ndimage.center_of_mass(heatmap, labeled, i)
            
            # Get max value in region
            max_value = heatmap[region_mask].max()
            
            # Get bounding box
            z_idx, y_idx, x_idx = np.where(region_mask)
            bbox = {
                'z': (int(z_idx.min()), int(z_idx.max())),
                'y': (int(y_idx.min()), int(y_idx.max())),
                'x': (int(x_idx.min()), int(x_idx.max())),
            }
            
            regions.append({
                'id': i,
                'centroid': centroid,
                'size': int(size),
                'max_value': float(max_value),
                'mean_value': float(heatmap[region_mask].mean()),
                'bounding_box': bbox
            })
    
    # Sort by max value (most likely fracture first)
    regions = sorted(regions, key=lambda x: x['max_value'], reverse=True)
    
    return regions


if __name__ == "__main__":
    import sys
    
    print("Fracture Localizer Module")
    print("Use with CT volume and segmentation masks to generate fracture heatmaps.")
