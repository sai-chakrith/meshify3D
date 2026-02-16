"""
Volume Resampling Module

Provides utilities for resampling CT volumes to isotropic
or target spacing with proper interpolation.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import nibabel as nib
from scipy import ndimage
import SimpleITK as sitk


class VolumeResampler:
    """
    CT Volume Resampler for spatial normalization.
    
    Handles resampling of CT volumes to target spacing
    with proper interpolation and anti-aliasing.
    
    Attributes:
        target_spacing: Target voxel spacing in mm (z, y, x)
        interpolation_order: Scipy interpolation order (0-5)
        anti_aliasing: Whether to apply Gaussian smoothing before downsampling
        padding_value: Value for padding outside volume bounds
    """
    
    def __init__(
        self,
        target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        interpolation_order: int = 1,
        anti_aliasing: bool = True,
        padding_value: float = -1000  # Air HU
    ):
        self.target_spacing = target_spacing
        self.interpolation_order = interpolation_order
        self.anti_aliasing = anti_aliasing
        self.padding_value = padding_value
    
    def resample(
        self,
        volume: np.ndarray,
        current_spacing: Tuple[float, float, float],
        affine: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Tuple[float, float, float], Optional[np.ndarray]]:
        """
        Resample volume to target spacing.
        
        Args:
            volume: 3D numpy array
            current_spacing: Current voxel spacing (z, y, x) in mm
            affine: Optional affine matrix to update
            
        Returns:
            Tuple of (resampled_volume, new_spacing, updated_affine)
        """
        # Calculate zoom factors
        zoom_factors = tuple(
            curr / target 
            for curr, target in zip(current_spacing, self.target_spacing)
        )
        
        # Check if resampling is needed
        if all(abs(z - 1.0) < 1e-6 for z in zoom_factors):
            print("Volume already at target spacing, skipping resampling")
            return volume, current_spacing, affine
        
        print(f"Resampling from spacing {current_spacing} to {self.target_spacing}")
        print(f"Zoom factors: {zoom_factors}")
        
        # Apply anti-aliasing (Gaussian blur) before downsampling
        if self.anti_aliasing:
            # Calculate sigma for each axis based on downsampling factor
            sigma = tuple(
                max(0, (1 / z - 1) / 2) if z < 1 else 0 
                for z in zoom_factors
            )
            if any(s > 0 for s in sigma):
                print(f"Applying anti-aliasing with sigma={sigma}")
                volume = ndimage.gaussian_filter(volume, sigma=sigma)
        
        # Resample using scipy zoom
        resampled = ndimage.zoom(
            volume,
            zoom_factors,
            order=self.interpolation_order,
            mode='constant',
            cval=self.padding_value
        )
        
        print(f"Resampled shape: {volume.shape} -> {resampled.shape}")
        
        # Update affine matrix if provided
        new_affine = None
        if affine is not None:
            new_affine = self._update_affine(affine, zoom_factors)
        
        return resampled, self.target_spacing, new_affine
    
    def resample_sitk(
        self,
        volume: np.ndarray,
        current_spacing: Tuple[float, float, float],
        affine: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Tuple[float, float, float], Optional[np.ndarray]]:
        """
        Resample volume using SimpleITK (recommended for medical images).
        
        Args:
            volume: 3D numpy array
            current_spacing: Current voxel spacing (z, y, x) in mm
            affine: Optional affine matrix to update
            
        Returns:
            Tuple of (resampled_volume, new_spacing, updated_affine)
        """
        # Create SimpleITK image
        # Note: SimpleITK uses (x, y, z) ordering for spacing
        sitk_spacing = (current_spacing[2], current_spacing[1], current_spacing[0])
        target_sitk_spacing = (
            self.target_spacing[2], 
            self.target_spacing[1], 
            self.target_spacing[0]
        )
        
        image = sitk.GetImageFromArray(volume)
        image.SetSpacing(sitk_spacing)
        
        # Calculate new size
        original_size = image.GetSize()
        new_size = [
            int(round(osz * ospc / nspc))
            for osz, ospc, nspc in zip(
                original_size, 
                sitk_spacing, 
                target_sitk_spacing
            )
        ]
        
        print(f"Resampling from spacing {current_spacing} to {self.target_spacing}")
        print(f"Size change: {original_size} -> {new_size}")
        
        # Set up resampler
        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing(target_sitk_spacing)
        resampler.SetSize(new_size)
        resampler.SetOutputDirection(image.GetDirection())
        resampler.SetOutputOrigin(image.GetOrigin())
        resampler.SetTransform(sitk.Transform())
        resampler.SetDefaultPixelValue(self.padding_value)
        
        # Choose interpolator based on order
        if self.interpolation_order == 0:
            resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        elif self.interpolation_order == 1:
            resampler.SetInterpolator(sitk.sitkLinear)
        else:
            resampler.SetInterpolator(sitk.sitkBSpline)
        
        # Perform resampling
        resampled_image = resampler.Execute(image)
        resampled = sitk.GetArrayFromImage(resampled_image)
        
        # Update affine matrix if provided
        new_affine = None
        if affine is not None:
            zoom_factors = tuple(
                curr / target 
                for curr, target in zip(current_spacing, self.target_spacing)
            )
            new_affine = self._update_affine(affine, zoom_factors)
        
        return resampled, self.target_spacing, new_affine
    
    def _update_affine(
        self,
        affine: np.ndarray,
        zoom_factors: Tuple[float, float, float]
    ) -> np.ndarray:
        """Update affine matrix for new spacing."""
        new_affine = affine.copy()
        
        # Update the voxel-to-world transformation
        # The affine maps voxel indices to world coordinates
        # When we resample, we change the voxel spacing, so we need to update the affine
        scale_matrix = np.diag([
            1 / zoom_factors[2],  # x
            1 / zoom_factors[1],  # y  
            1 / zoom_factors[0],  # z
            1
        ])
        
        new_affine = affine @ scale_matrix
        
        return new_affine
    
    def resample_to_isotropic(
        self,
        volume: np.ndarray,
        current_spacing: Tuple[float, float, float],
        target_spacing: Optional[float] = None,
        affine: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Tuple[float, float, float], Optional[np.ndarray]]:
        """
        Resample volume to isotropic spacing.
        
        Args:
            volume: 3D numpy array
            current_spacing: Current voxel spacing (z, y, x) in mm
            target_spacing: Target isotropic spacing (default: minimum current)
            affine: Optional affine matrix to update
            
        Returns:
            Tuple of (resampled_volume, new_spacing, updated_affine)
        """
        if target_spacing is None:
            # Use minimum spacing as target
            target_spacing = min(current_spacing)
        
        self.target_spacing = (target_spacing, target_spacing, target_spacing)
        return self.resample_sitk(volume, current_spacing, affine)


def resample_to_isotropic(
    volume: np.ndarray,
    current_spacing: Tuple[float, float, float],
    target_spacing: float = 1.0,
    interpolation_order: int = 1,
    affine: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Tuple[float, float, float], Optional[np.ndarray]]:
    """
    Convenience function to resample volume to isotropic spacing.
    
    Args:
        volume: 3D numpy array
        current_spacing: Current voxel spacing (z, y, x) in mm
        target_spacing: Target isotropic spacing in mm
        interpolation_order: Interpolation order (0-5)
        affine: Optional affine matrix to update
        
    Returns:
        Tuple of (resampled_volume, new_spacing, updated_affine)
    """
    resampler = VolumeResampler(
        target_spacing=(target_spacing, target_spacing, target_spacing),
        interpolation_order=interpolation_order
    )
    return resampler.resample_sitk(volume, current_spacing, affine)


def resample_nifti(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    interpolation_order: int = 1
) -> Path:
    """
    Resample a NIfTI file to target spacing.
    
    Args:
        input_path: Path to input NIfTI file
        output_path: Path to output NIfTI file
        target_spacing: Target voxel spacing (z, y, x) in mm
        interpolation_order: Interpolation order (0-5)
        
    Returns:
        Path to output file
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Load NIfTI
    print(f"Loading {input_path}...")
    nii = nib.load(str(input_path))
    volume = nii.get_fdata().astype(np.float32)
    affine = nii.affine
    
    # Get current spacing from affine
    current_spacing = tuple(abs(affine[i, i]) for i in range(3))
    current_spacing = (current_spacing[2], current_spacing[1], current_spacing[0])
    
    print(f"Current spacing: {current_spacing}")
    print(f"Target spacing: {target_spacing}")
    
    # Resample
    resampler = VolumeResampler(
        target_spacing=target_spacing,
        interpolation_order=interpolation_order
    )
    resampled, new_spacing, new_affine = resampler.resample_sitk(
        volume, current_spacing, affine
    )
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nii_out = nib.Nifti1Image(resampled, new_affine)
    nib.save(nii_out, str(output_path))
    
    print(f"Saved resampled volume to {output_path}")
    print(f"New shape: {resampled.shape}")
    
    return output_path


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        target = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
        
        resample_nifti(
            input_path,
            output_path,
            target_spacing=(target, target, target)
        )
    else:
        print("Usage: python resampling.py <input.nii.gz> <output.nii.gz> [target_spacing]")
