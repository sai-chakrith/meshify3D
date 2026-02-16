"""
DICOM to NIfTI Converter

Provides utilities for converting DICOM series to NIfTI format
with proper handling of orientation, spacing, and coordinate systems.
"""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
from dataclasses import dataclass

import numpy as np
import nibabel as nib
from nibabel.orientations import axcodes2ornt, ornt_transform, apply_orientation
import SimpleITK as sitk
from tqdm import tqdm

from .dicom_loader import DICOMLoader, DICOMMetadata, load_dicom_series


@dataclass
class NIfTIInfo:
    """Information about generated NIfTI file."""
    filepath: Path
    shape: Tuple[int, ...]
    voxel_spacing: Tuple[float, float, float]
    orientation: str
    dtype: np.dtype
    affine: np.ndarray
    
    def to_dict(self) -> Dict:
        return {
            "filepath": str(self.filepath),
            "shape": self.shape,
            "voxel_spacing": self.voxel_spacing,
            "orientation": self.orientation,
            "dtype": str(self.dtype),
        }


class DICOMToNIfTIConverter:
    """
    Converter for DICOM series to NIfTI format.
    
    Handles:
    - Proper affine matrix calculation
    - Gantry tilt correction
    - Orientation standardization (RAS/LPS)
    - Compression options
    
    Attributes:
        output_dtype: Data type for output NIfTI (float32, int16)
        compress: Whether to compress output files (.nii.gz)
        reorient: Whether to reorient to standard orientation
        target_orientation: Target orientation (RAS, LPS, etc.)
    """
    
    def __init__(
        self,
        output_dtype: str = "float32",
        compress: bool = True,
        reorient: bool = True,
        target_orientation: str = "RAS"
    ):
        self.output_dtype = np.dtype(output_dtype)
        self.compress = compress
        self.reorient = reorient
        self.target_orientation = target_orientation
    
    def convert(
        self,
        dicom_dir: Union[str, Path],
        output_path: Union[str, Path],
        series_uid: Optional[str] = None,
        method: str = "sitk"
    ) -> NIfTIInfo:
        """
        Convert DICOM series to NIfTI format.
        
        Args:
            dicom_dir: Path to directory containing DICOM files
            output_path: Output path for NIfTI file
            series_uid: Specific series UID to convert
            method: Conversion method ('sitk' or 'custom')
            
        Returns:
            NIfTIInfo object with output file information
        """
        dicom_dir = Path(dicom_dir)
        output_path = Path(output_path)
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Add proper extension
        if self.compress and not str(output_path).endswith('.nii.gz'):
            if str(output_path).endswith('.nii'):
                output_path = Path(str(output_path) + '.gz')
            else:
                output_path = Path(str(output_path) + '.nii.gz')
        elif not self.compress and not str(output_path).endswith('.nii'):
            output_path = Path(str(output_path) + '.nii')
        
        if method == "sitk":
            return self._convert_sitk(dicom_dir, output_path, series_uid)
        else:
            return self._convert_custom(dicom_dir, output_path, series_uid)
    
    def _convert_sitk(
        self,
        dicom_dir: Path,
        output_path: Path,
        series_uid: Optional[str] = None
    ) -> NIfTIInfo:
        """Convert using SimpleITK (recommended for robust handling)."""
        print(f"Reading DICOM series from {dicom_dir}...")
        
        # Read DICOM series
        reader = sitk.ImageSeriesReader()
        
        # Get series IDs
        series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
        
        if not series_ids:
            raise ValueError(f"No DICOM series found in {dicom_dir}")
        
        # Select series
        if series_uid and series_uid in series_ids:
            selected_series = series_uid
        else:
            if len(series_ids) > 1:
                print(f"Multiple series found: {len(series_ids)}. Using first one.")
            selected_series = series_ids[0]
        
        # Get file names for series
        dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir), selected_series)
        reader.SetFileNames(dicom_names)
        
        # Read image
        print("Loading volume...")
        image = reader.Execute()
        
        # Get original orientation
        direction = np.array(image.GetDirection()).reshape(3, 3)
        spacing = image.GetSpacing()
        origin = image.GetOrigin()
        
        # Convert to numpy array
        volume = sitk.GetArrayFromImage(image)
        
        # Reorient if requested
        if self.reorient:
            print(f"Reorienting to {self.target_orientation}...")
            image = self._reorient_sitk(image, self.target_orientation)
            volume = sitk.GetArrayFromImage(image)
            direction = np.array(image.GetDirection()).reshape(3, 3)
            spacing = image.GetSpacing()
            origin = image.GetOrigin()
        
        # Create affine matrix
        affine = self._create_affine(direction, spacing, origin)
        
        # Convert dtype
        volume = volume.astype(self.output_dtype)
        
        # Create NIfTI image
        # Note: NIfTI uses RAS orientation internally
        # SimpleITK uses (z, y, x) for array and (x, y, z) for spacing
        nii_img = nib.Nifti1Image(volume, affine)
        
        # Save
        print(f"Saving to {output_path}...")
        nib.save(nii_img, str(output_path))
        
        # Determine orientation string
        orientation_str = ''.join(nib.aff2axcodes(affine))
        
        return NIfTIInfo(
            filepath=output_path,
            shape=volume.shape,
            voxel_spacing=(spacing[2], spacing[1], spacing[0]),  # z, y, x
            orientation=orientation_str,
            dtype=volume.dtype,
            affine=affine
        )
    
    def _reorient_sitk(
        self,
        image: sitk.Image,
        target_orientation: str
    ) -> sitk.Image:
        """Reorient SimpleITK image to target orientation."""
        # Map orientation string to SimpleITK orientation
        orientation_map = {
            "RAS": sitk.DICOMOrientImageFilter_RAS,
            "LPS": sitk.DICOMOrientImageFilter_LPS,
            "RAI": sitk.DICOMOrientImageFilter_RAI,
            "LPI": sitk.DICOMOrientImageFilter_LPI,
        }
        
        if target_orientation not in orientation_map:
            print(f"Unknown orientation {target_orientation}, keeping original")
            return image
        
        # Apply orientation filter
        orienter = sitk.DICOMOrientImageFilter()
        orienter.SetDesiredCoordinateOrientation(orientation_map[target_orientation])
        return orienter.Execute(image)
    
    def _convert_custom(
        self,
        dicom_dir: Path,
        output_path: Path,
        series_uid: Optional[str] = None
    ) -> NIfTIInfo:
        """Convert using custom implementation (pydicom + nibabel)."""
        # Load DICOM series
        volume, metadata = load_dicom_series(dicom_dir, series_uid)
        
        # Create affine from DICOM metadata
        affine = self._create_affine_from_dicom(metadata)
        
        # Handle gantry tilt if present
        if abs(metadata.gantry_tilt) > 0.1:
            print(f"Correcting gantry tilt: {metadata.gantry_tilt}°")
            volume, affine = self._correct_gantry_tilt(
                volume, affine, metadata.gantry_tilt
            )
        
        # Reorient if requested
        if self.reorient:
            print(f"Reorienting to {self.target_orientation}...")
            volume, affine = self._reorient_nibabel(volume, affine)
        
        # Convert dtype
        volume = volume.astype(self.output_dtype)
        
        # Create and save NIfTI
        nii_img = nib.Nifti1Image(volume, affine)
        print(f"Saving to {output_path}...")
        nib.save(nii_img, str(output_path))
        
        # Determine orientation string
        orientation_str = ''.join(nib.aff2axcodes(affine))
        
        return NIfTIInfo(
            filepath=output_path,
            shape=volume.shape,
            voxel_spacing=metadata.get_voxel_spacing(),
            orientation=orientation_str,
            dtype=volume.dtype,
            affine=affine
        )
    
    def _create_affine(
        self,
        direction: np.ndarray,
        spacing: Tuple[float, float, float],
        origin: Tuple[float, float, float]
    ) -> np.ndarray:
        """Create affine matrix from SimpleITK parameters."""
        # SimpleITK uses (x, y, z) ordering
        affine = np.eye(4)
        
        # Scale by spacing
        scale = np.diag([spacing[0], spacing[1], spacing[2]])
        affine[:3, :3] = direction @ scale
        affine[:3, 3] = origin
        
        return affine
    
    def _create_affine_from_dicom(self, metadata: DICOMMetadata) -> np.ndarray:
        """Create affine matrix from DICOM metadata."""
        # Get image orientation (direction cosines)
        orientation = metadata.image_orientation
        row_cosines = np.array(orientation[:3])
        col_cosines = np.array(orientation[3:])
        
        # Calculate slice normal (cross product)
        slice_normal = np.cross(row_cosines, col_cosines)
        
        # Get spacing
        spacing_z = metadata.spacing_between_slices or metadata.slice_thickness
        spacing_y, spacing_x = metadata.pixel_spacing
        
        # Get origin from first slice
        if metadata.image_position_patient:
            origin = np.array(metadata.image_position_patient[0])
        else:
            origin = np.array([0, 0, 0])
        
        # Build affine matrix
        affine = np.eye(4)
        affine[:3, 0] = row_cosines * spacing_x
        affine[:3, 1] = col_cosines * spacing_y
        affine[:3, 2] = slice_normal * spacing_z
        affine[:3, 3] = origin
        
        return affine
    
    def _correct_gantry_tilt(
        self,
        volume: np.ndarray,
        affine: np.ndarray,
        gantry_tilt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Correct for gantry tilt in CT scans."""
        from scipy import ndimage
        
        # Convert tilt to radians
        tilt_rad = np.radians(gantry_tilt)
        
        # Calculate shear matrix
        shear_matrix = np.array([
            [1, 0, 0],
            [0, 1, -np.tan(tilt_rad)],
            [0, 0, 1]
        ])
        
        # Apply shear transformation
        corrected_volume = ndimage.affine_transform(
            volume,
            matrix=np.linalg.inv(shear_matrix),
            order=1,
            mode='constant',
            cval=-1000  # Air HU value
        )
        
        # Update affine matrix
        full_shear = np.eye(4)
        full_shear[:3, :3] = shear_matrix
        corrected_affine = affine @ full_shear
        
        return corrected_volume, corrected_affine
    
    def _reorient_nibabel(
        self,
        volume: np.ndarray,
        affine: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Reorient volume using nibabel."""
        # Create temporary NIfTI image
        img = nib.Nifti1Image(volume, affine)
        
        # Get current orientation
        current_ornt = nib.io_orientation(affine)
        
        # Get target orientation
        target_ornt = axcodes2ornt(self.target_orientation)
        
        # Calculate transformation
        transform = ornt_transform(current_ornt, target_ornt)
        
        # Apply transformation
        reoriented_data = apply_orientation(volume, transform)
        reoriented_affine = affine @ nib.orientations.inv_ornt_aff(
            transform, volume.shape
        )
        
        return reoriented_data, reoriented_affine


def convert_dicom_to_nifti(
    dicom_dir: Union[str, Path],
    output_path: Union[str, Path],
    series_uid: Optional[str] = None,
    **kwargs
) -> NIfTIInfo:
    """
    Convenience function to convert DICOM to NIfTI.
    
    Args:
        dicom_dir: Path to directory containing DICOM files
        output_path: Output path for NIfTI file
        series_uid: Specific series UID to convert
        **kwargs: Additional arguments for DICOMToNIfTIConverter
        
    Returns:
        NIfTIInfo object with output file information
    """
    converter = DICOMToNIfTIConverter(**kwargs)
    return converter.convert(dicom_dir, output_path, series_uid)


def batch_convert(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    **kwargs
) -> Dict[str, NIfTIInfo]:
    """
    Batch convert multiple DICOM series to NIfTI.
    
    Assumes input_dir contains subdirectories, each with one DICOM series.
    
    Args:
        input_dir: Directory containing subdirectories with DICOM series
        output_dir: Output directory for NIfTI files
        **kwargs: Additional arguments for DICOMToNIfTIConverter
        
    Returns:
        Dictionary mapping series names to NIfTIInfo objects
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    converter = DICOMToNIfTIConverter(**kwargs)
    results = {}
    
    # Find all subdirectories
    subdirs = [d for d in input_dir.iterdir() if d.is_dir()]
    
    for subdir in tqdm(subdirs, desc="Converting DICOM series"):
        try:
            output_path = output_dir / f"{subdir.name}.nii.gz"
            info = converter.convert(subdir, output_path)
            results[subdir.name] = info
        except Exception as e:
            print(f"Failed to convert {subdir.name}: {e}")
    
    return results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        dicom_path = sys.argv[1]
        output_path = sys.argv[2]
        
        print(f"Converting {dicom_path} to {output_path}")
        info = convert_dicom_to_nifti(dicom_path, output_path)
        
        print(f"\nConversion complete!")
        print(f"Output: {info.filepath}")
        print(f"Shape: {info.shape}")
        print(f"Voxel spacing: {info.voxel_spacing}")
        print(f"Orientation: {info.orientation}")
    else:
        print("Usage: python dicom_to_nifti.py <dicom_directory> <output_path>")
