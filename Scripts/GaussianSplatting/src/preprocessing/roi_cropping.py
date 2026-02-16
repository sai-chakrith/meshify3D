"""
ROI Cropping Module

Provides utilities for cropping CT volumes to regions of interest,
specifically optimized for cervical spine extraction.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import nibabel as nib
from scipy import ndimage


class ROICropper:
    """
    Region of Interest Cropper for CT volumes.
    
    Automatically detects and crops cervical spine region
    from whole-body or spine CT scans.
    
    Attributes:
        target_region: Target anatomical region (cervical, thoracic, etc.)
        margin_mm: Margin around detected region in mm
        fallback_center_crop: Use center crop if detection fails
        fallback_size_mm: Size for fallback center crop
    """
    
    # Approximate vertebra positions (relative from top of spine)
    VERTEBRA_REGIONS = {
        'cervical': {
            'start_ratio': 0.0,    # Top of spine
            'end_ratio': 0.12,     # C1-C7 (approx 12% of spine length)
            'expected_count': 7,
        },
        'thoracic': {
            'start_ratio': 0.12,
            'end_ratio': 0.55,     # T1-T12
            'expected_count': 12,
        },
        'lumbar': {
            'start_ratio': 0.55,
            'end_ratio': 0.75,     # L1-L5
            'expected_count': 5,
        },
        'sacral': {
            'start_ratio': 0.75,
            'end_ratio': 1.0,      # S1-S5 + coccyx
            'expected_count': 5,
        },
        'full_spine': {
            'start_ratio': 0.0,
            'end_ratio': 1.0,
            'expected_count': 33,
        }
    }
    
    def __init__(
        self,
        target_region: str = "cervical",
        margin_mm: float = 20.0,
        fallback_center_crop: bool = True,
        fallback_size_mm: Tuple[float, float, float] = (200, 200, 250),
        bone_threshold: float = 200  # HU threshold for bone
    ):
        self.target_region = target_region.lower()
        self.margin_mm = margin_mm
        self.fallback_center_crop = fallback_center_crop
        self.fallback_size_mm = fallback_size_mm
        self.bone_threshold = bone_threshold
        
        if self.target_region not in self.VERTEBRA_REGIONS:
            raise ValueError(
                f"Unknown target region: {target_region}. "
                f"Available: {list(self.VERTEBRA_REGIONS.keys())}"
            )
    
    def crop(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        affine: Optional[np.ndarray] = None,
        segmentation_mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Tuple[slice, ...], Optional[np.ndarray]]:
        """
        Crop volume to target region.
        
        Args:
            volume: 3D numpy array (z, y, x)
            spacing: Voxel spacing in mm (z, y, x)
            affine: Optional affine matrix to update
            segmentation_mask: Optional pre-computed spine segmentation
            
        Returns:
            Tuple of (cropped_volume, crop_slices, updated_affine)
        """
        try:
            if segmentation_mask is not None:
                # Use provided segmentation mask
                crop_slices = self._crop_from_mask(
                    segmentation_mask, spacing
                )
            else:
                # Detect spine region automatically
                crop_slices = self._detect_and_crop(volume, spacing)
            
            # Apply cropping
            cropped = volume[crop_slices]
            
            # Update affine
            new_affine = None
            if affine is not None:
                new_affine = self._update_affine_for_crop(affine, crop_slices)
            
            print(f"Cropped from {volume.shape} to {cropped.shape}")
            
            return cropped, crop_slices, new_affine
            
        except Exception as e:
            print(f"ROI detection failed: {e}")
            
            if self.fallback_center_crop:
                print("Using fallback center crop...")
                return self._center_crop(volume, spacing, affine)
            else:
                raise
    
    def _detect_and_crop(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> Tuple[slice, ...]:
        """Detect spine region and compute crop slices."""
        # Create bone mask
        bone_mask = volume > self.bone_threshold
        
        # Find largest connected component (likely spine + ribs)
        labeled, num_features = ndimage.label(bone_mask)
        if num_features == 0:
            raise ValueError("No bone structures detected")
        
        # Get component sizes
        component_sizes = ndimage.sum(
            bone_mask, labeled, range(1, num_features + 1)
        )
        largest_component = np.argmax(component_sizes) + 1
        
        # Keep only largest component
        spine_mask = labeled == largest_component
        
        # Find bounding box
        z_indices = np.where(spine_mask.any(axis=(1, 2)))[0]
        y_indices = np.where(spine_mask.any(axis=(0, 2)))[0]
        x_indices = np.where(spine_mask.any(axis=(0, 1)))[0]
        
        if len(z_indices) == 0:
            raise ValueError("No spine region detected")
        
        # Get full spine extent
        z_min, z_max = z_indices.min(), z_indices.max()
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        
        spine_length = z_max - z_min
        
        # Compute target region bounds
        region_info = self.VERTEBRA_REGIONS[self.target_region]
        target_z_start = z_min + int(spine_length * region_info['start_ratio'])
        target_z_end = z_min + int(spine_length * region_info['end_ratio'])
        
        # Add margin (convert mm to voxels)
        margin_z = int(self.margin_mm / spacing[0])
        margin_y = int(self.margin_mm / spacing[1])
        margin_x = int(self.margin_mm / spacing[2])
        
        # Compute final crop bounds with margin
        z_start = max(0, target_z_start - margin_z)
        z_end = min(volume.shape[0], target_z_end + margin_z)
        y_start = max(0, y_min - margin_y)
        y_end = min(volume.shape[1], y_max + margin_y)
        x_start = max(0, x_min - margin_x)
        x_end = min(volume.shape[2], x_max + margin_x)
        
        return (
            slice(z_start, z_end),
            slice(y_start, y_end),
            slice(x_start, x_end)
        )
    
    def _crop_from_mask(
        self,
        mask: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> Tuple[slice, ...]:
        """Compute crop slices from segmentation mask."""
        # Find bounding box of mask
        z_indices = np.where(mask.any(axis=(1, 2)))[0]
        y_indices = np.where(mask.any(axis=(0, 2)))[0]
        x_indices = np.where(mask.any(axis=(0, 1)))[0]
        
        if len(z_indices) == 0:
            raise ValueError("Empty segmentation mask")
        
        # Add margin
        margin_z = int(self.margin_mm / spacing[0])
        margin_y = int(self.margin_mm / spacing[1])
        margin_x = int(self.margin_mm / spacing[2])
        
        z_start = max(0, z_indices.min() - margin_z)
        z_end = min(mask.shape[0], z_indices.max() + margin_z + 1)
        y_start = max(0, y_indices.min() - margin_y)
        y_end = min(mask.shape[1], y_indices.max() + margin_y + 1)
        x_start = max(0, x_indices.min() - margin_x)
        x_end = min(mask.shape[2], x_indices.max() + margin_x + 1)
        
        return (
            slice(z_start, z_end),
            slice(y_start, y_end),
            slice(x_start, x_end)
        )
    
    def _center_crop(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        affine: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Tuple[slice, ...], Optional[np.ndarray]]:
        """Fallback center crop with fixed size."""
        # Convert mm to voxels
        crop_size = tuple(
            int(size_mm / sp) 
            for size_mm, sp in zip(self.fallback_size_mm, spacing)
        )
        
        # Compute center crop slices
        center = tuple(s // 2 for s in volume.shape)
        half_size = tuple(s // 2 for s in crop_size)
        
        crop_slices = tuple(
            slice(max(0, c - h), min(vol_s, c + h))
            for c, h, vol_s in zip(center, half_size, volume.shape)
        )
        
        cropped = volume[crop_slices]
        
        new_affine = None
        if affine is not None:
            new_affine = self._update_affine_for_crop(affine, crop_slices)
        
        return cropped, crop_slices, new_affine
    
    def _update_affine_for_crop(
        self,
        affine: np.ndarray,
        crop_slices: Tuple[slice, ...]
    ) -> np.ndarray:
        """Update affine matrix for cropped volume."""
        new_affine = affine.copy()
        
        # Get crop offsets
        offsets = [s.start for s in crop_slices]
        
        # Update origin in affine
        # The origin is stored in the last column of the affine matrix
        # We need to account for the voxel offset
        offset_mm = affine[:3, :3] @ np.array(offsets)
        new_affine[:3, 3] = affine[:3, 3] + offset_mm
        
        return new_affine


def crop_cervical_spine(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    margin_mm: float = 20.0,
    affine: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Tuple[slice, ...], Optional[np.ndarray]]:
    """
    Convenience function to crop to cervical spine region.
    
    Args:
        volume: 3D numpy array (z, y, x)
        spacing: Voxel spacing in mm (z, y, x)
        margin_mm: Margin around detected region in mm
        affine: Optional affine matrix to update
        
    Returns:
        Tuple of (cropped_volume, crop_slices, updated_affine)
    """
    cropper = ROICropper(
        target_region="cervical",
        margin_mm=margin_mm
    )
    return cropper.crop(volume, spacing, affine)


def crop_nifti_to_roi(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    target_region: str = "cervical",
    margin_mm: float = 20.0
) -> Path:
    """
    Crop a NIfTI file to target region.
    
    Args:
        input_path: Path to input NIfTI file
        output_path: Path to output NIfTI file
        target_region: Target anatomical region
        margin_mm: Margin around region in mm
        
    Returns:
        Path to output file
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    print(f"Loading {input_path}...")
    nii = nib.load(str(input_path))
    volume = nii.get_fdata().astype(np.float32)
    affine = nii.affine
    
    # Get spacing from affine
    spacing = tuple(abs(affine[i, i]) for i in range(3))
    spacing = (spacing[2], spacing[1], spacing[0])  # Convert to (z, y, x)
    
    print(f"Volume shape: {volume.shape}")
    print(f"Spacing: {spacing}")
    
    # Crop
    cropper = ROICropper(
        target_region=target_region,
        margin_mm=margin_mm
    )
    cropped, crop_slices, new_affine = cropper.crop(volume, spacing, affine)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nii_out = nib.Nifti1Image(cropped, new_affine)
    nib.save(nii_out, str(output_path))
    
    print(f"Saved cropped volume to {output_path}")
    print(f"Cropped shape: {cropped.shape}")
    
    return output_path


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        region = sys.argv[3] if len(sys.argv) > 3 else "cervical"
        
        crop_nifti_to_roi(input_path, output_path, region)
    else:
        print("Usage: python roi_cropping.py <input.nii.gz> <output.nii.gz> [region]")
        print("Regions: cervical, thoracic, lumbar, sacral, full_spine")
