"""
DICOM Loader Module

Provides utilities for loading DICOM files and extracting metadata
from CT scan series, specifically optimized for spine imaging.
"""

import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from tqdm import tqdm


@dataclass
class DICOMMetadata:
    """Container for DICOM metadata."""
    patient_id: str
    study_id: str
    series_id: str
    modality: str
    manufacturer: str
    slice_thickness: float
    pixel_spacing: Tuple[float, float]
    image_orientation: Tuple[float, ...]
    image_position_patient: List[Tuple[float, float, float]]
    rows: int
    columns: int
    num_slices: int
    rescale_slope: float
    rescale_intercept: float
    window_center: Optional[float]
    window_width: Optional[float]
    kvp: Optional[float]
    exposure: Optional[int]
    gantry_tilt: float
    spacing_between_slices: Optional[float]
    
    def get_voxel_spacing(self) -> Tuple[float, float, float]:
        """Get voxel spacing in (z, y, x) order."""
        spacing_z = self.spacing_between_slices or self.slice_thickness
        return (spacing_z, self.pixel_spacing[0], self.pixel_spacing[1])
    
    def to_dict(self) -> Dict:
        """Convert metadata to dictionary."""
        return {
            "patient_id": self.patient_id,
            "study_id": self.study_id,
            "series_id": self.series_id,
            "modality": self.modality,
            "manufacturer": self.manufacturer,
            "slice_thickness": self.slice_thickness,
            "pixel_spacing": self.pixel_spacing,
            "voxel_spacing": self.get_voxel_spacing(),
            "rows": self.rows,
            "columns": self.columns,
            "num_slices": self.num_slices,
            "rescale_slope": self.rescale_slope,
            "rescale_intercept": self.rescale_intercept,
            "window_center": self.window_center,
            "window_width": self.window_width,
            "gantry_tilt": self.gantry_tilt,
        }


class DICOMLoader:
    """
    DICOM Series Loader for CT Scans.
    
    Handles loading of DICOM series with proper slice ordering,
    HU conversion, and metadata extraction.
    
    Attributes:
        validate: Whether to validate DICOM files before loading
        allow_multiframe: Whether to allow multi-frame DICOM files
        force_read: Force reading even if missing critical metadata
    """
    
    def __init__(
        self,
        validate: bool = True,
        allow_multiframe: bool = True,
        force_read: bool = False,
        num_workers: int = 4
    ):
        self.validate = validate
        self.allow_multiframe = allow_multiframe
        self.force_read = force_read
        self.num_workers = num_workers
    
    def load_series(
        self,
        dicom_dir: Union[str, Path],
        series_uid: Optional[str] = None
    ) -> Tuple[np.ndarray, DICOMMetadata]:
        """
        Load a DICOM series from a directory.
        
        Args:
            dicom_dir: Path to directory containing DICOM files
            series_uid: Specific series UID to load (if multiple series exist)
            
        Returns:
            Tuple of (volume array in HU, metadata)
        """
        dicom_dir = Path(dicom_dir)
        
        if not dicom_dir.exists():
            raise FileNotFoundError(f"DICOM directory not found: {dicom_dir}")
        
        # Find all DICOM files
        dicom_files = self._find_dicom_files(dicom_dir)
        
        if not dicom_files:
            raise ValueError(f"No DICOM files found in {dicom_dir}")
        
        # Read all DICOM files
        print(f"Loading {len(dicom_files)} DICOM files...")
        slices = self._load_dicom_files(dicom_files)
        
        # Filter by series UID if specified
        if series_uid:
            slices = [s for s in slices if s.SeriesInstanceUID == series_uid]
        else:
            # If multiple series, use the one with most slices
            series_groups = self._group_by_series(slices)
            if len(series_groups) > 1:
                warnings.warn(
                    f"Multiple series found ({len(series_groups)}). "
                    "Using the series with most slices."
                )
            slices = max(series_groups.values(), key=len)
        
        if not slices:
            raise ValueError("No valid DICOM slices found for the specified series")
        
        # Sort slices by position
        slices = self._sort_slices(slices)
        
        # Extract metadata
        metadata = self._extract_metadata(slices)
        
        # Create volume array
        volume = self._create_volume(slices, metadata)
        
        return volume, metadata
    
    def _find_dicom_files(self, directory: Path) -> List[Path]:
        """Find all DICOM files in a directory."""
        dicom_files = []
        
        # Common DICOM extensions
        extensions = {'.dcm', '.dicom', '.ima', ''}
        
        for root, _, files in os.walk(directory):
            for file in files:
                filepath = Path(root) / file
                if filepath.suffix.lower() in extensions:
                    # Quick check if it's a valid DICOM
                    if self._is_dicom_file(filepath):
                        dicom_files.append(filepath)
        
        return sorted(dicom_files)
    
    def _is_dicom_file(self, filepath: Path) -> bool:
        """Check if a file is a valid DICOM file."""
        try:
            with open(filepath, 'rb') as f:
                # Check for DICOM magic number at offset 128
                f.seek(128)
                return f.read(4) == b'DICM'
        except Exception:
            return False
    
    def _load_dicom_files(
        self,
        filepaths: List[Path]
    ) -> List[Dataset]:
        """Load DICOM files in parallel."""
        slices = []
        
        def load_single(filepath):
            try:
                ds = pydicom.dcmread(
                    str(filepath),
                    force=self.force_read,
                    stop_before_pixels=False
                )
                # Only include CT images
                if hasattr(ds, 'Modality') and ds.Modality == 'CT':
                    return ds
            except (InvalidDicomError, Exception) as e:
                if self.validate:
                    warnings.warn(f"Failed to read {filepath}: {e}")
            return None
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(load_single, fp): fp 
                for fp in filepaths
            }
            
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Reading DICOM files"
            ):
                result = future.result()
                if result is not None:
                    slices.append(result)
        
        return slices
    
    def _group_by_series(
        self,
        slices: List[Dataset]
    ) -> Dict[str, List[Dataset]]:
        """Group DICOM slices by series UID."""
        groups = {}
        for slice_ds in slices:
            series_uid = getattr(slice_ds, 'SeriesInstanceUID', 'unknown')
            if series_uid not in groups:
                groups[series_uid] = []
            groups[series_uid].append(slice_ds)
        return groups
    
    def _sort_slices(self, slices: List[Dataset]) -> List[Dataset]:
        """Sort DICOM slices by slice location or instance number."""
        def get_sort_key(ds):
            # Prefer ImagePositionPatient z-coordinate
            if hasattr(ds, 'ImagePositionPatient'):
                return float(ds.ImagePositionPatient[2])
            # Fall back to SliceLocation
            if hasattr(ds, 'SliceLocation'):
                return float(ds.SliceLocation)
            # Last resort: InstanceNumber
            if hasattr(ds, 'InstanceNumber'):
                return float(ds.InstanceNumber)
            return 0
        
        return sorted(slices, key=get_sort_key)
    
    def _extract_metadata(self, slices: List[Dataset]) -> DICOMMetadata:
        """Extract metadata from DICOM slices."""
        first_slice = slices[0]
        
        # Calculate spacing between slices
        spacing_between = None
        if len(slices) > 1 and hasattr(slices[0], 'ImagePositionPatient'):
            positions = [s.ImagePositionPatient[2] for s in slices[:2]]
            spacing_between = abs(positions[1] - positions[0])
        
        # Extract all image positions
        image_positions = []
        for s in slices:
            if hasattr(s, 'ImagePositionPatient'):
                pos = tuple(float(x) for x in s.ImagePositionPatient)
                image_positions.append(pos)
        
        # Get pixel spacing
        pixel_spacing = (1.0, 1.0)
        if hasattr(first_slice, 'PixelSpacing'):
            pixel_spacing = tuple(float(x) for x in first_slice.PixelSpacing)
        
        # Get image orientation
        orientation = (1, 0, 0, 0, 1, 0)  # Default: axial
        if hasattr(first_slice, 'ImageOrientationPatient'):
            orientation = tuple(float(x) for x in first_slice.ImageOrientationPatient)
        
        # Get gantry tilt
        gantry_tilt = 0.0
        if hasattr(first_slice, 'GantryDetectorTilt'):
            gantry_tilt = float(first_slice.GantryDetectorTilt)
        
        return DICOMMetadata(
            patient_id=getattr(first_slice, 'PatientID', 'unknown'),
            study_id=getattr(first_slice, 'StudyInstanceUID', 'unknown'),
            series_id=getattr(first_slice, 'SeriesInstanceUID', 'unknown'),
            modality=getattr(first_slice, 'Modality', 'CT'),
            manufacturer=getattr(first_slice, 'Manufacturer', 'unknown'),
            slice_thickness=float(getattr(first_slice, 'SliceThickness', 1.0)),
            pixel_spacing=pixel_spacing,
            image_orientation=orientation,
            image_position_patient=image_positions,
            rows=int(first_slice.Rows),
            columns=int(first_slice.Columns),
            num_slices=len(slices),
            rescale_slope=float(getattr(first_slice, 'RescaleSlope', 1.0)),
            rescale_intercept=float(getattr(first_slice, 'RescaleIntercept', 0.0)),
            window_center=float(first_slice.WindowCenter) if hasattr(first_slice, 'WindowCenter') else None,
            window_width=float(first_slice.WindowWidth) if hasattr(first_slice, 'WindowWidth') else None,
            kvp=float(first_slice.KVP) if hasattr(first_slice, 'KVP') else None,
            exposure=int(first_slice.Exposure) if hasattr(first_slice, 'Exposure') else None,
            gantry_tilt=gantry_tilt,
            spacing_between_slices=spacing_between,
        )
    
    def _create_volume(
        self,
        slices: List[Dataset],
        metadata: DICOMMetadata
    ) -> np.ndarray:
        """Create 3D volume array from DICOM slices with HU conversion."""
        # Initialize volume array
        volume = np.zeros(
            (len(slices), metadata.rows, metadata.columns),
            dtype=np.float32
        )
        
        # Fill volume with pixel data, converting to HU
        for i, slice_ds in enumerate(tqdm(slices, desc="Creating volume")):
            pixel_array = slice_ds.pixel_array.astype(np.float32)
            
            # Apply rescale to convert to Hounsfield Units
            hu_array = (
                pixel_array * metadata.rescale_slope + 
                metadata.rescale_intercept
            )
            
            volume[i] = hu_array
        
        return volume


def load_dicom_series(
    dicom_dir: Union[str, Path],
    series_uid: Optional[str] = None,
    **kwargs
) -> Tuple[np.ndarray, DICOMMetadata]:
    """
    Convenience function to load a DICOM series.
    
    Args:
        dicom_dir: Path to directory containing DICOM files
        series_uid: Specific series UID to load
        **kwargs: Additional arguments for DICOMLoader
        
    Returns:
        Tuple of (volume array in HU, metadata)
    """
    loader = DICOMLoader(**kwargs)
    return loader.load_series(dicom_dir, series_uid)


def get_dicom_metadata(
    dicom_dir: Union[str, Path],
    series_uid: Optional[str] = None
) -> DICOMMetadata:
    """
    Get metadata from a DICOM series without loading pixel data.
    
    Args:
        dicom_dir: Path to directory containing DICOM files
        series_uid: Specific series UID to query
        
    Returns:
        DICOMMetadata object
    """
    dicom_dir = Path(dicom_dir)
    
    # Find first DICOM file
    for root, _, files in os.walk(dicom_dir):
        for file in files:
            filepath = Path(root) / file
            try:
                ds = pydicom.dcmread(str(filepath), stop_before_pixels=True)
                if hasattr(ds, 'Modality') and ds.Modality == 'CT':
                    if series_uid is None or ds.SeriesInstanceUID == series_uid:
                        # Count total slices
                        loader = DICOMLoader()
                        dicom_files = loader._find_dicom_files(dicom_dir)
                        slices = []
                        for fp in dicom_files:
                            try:
                                s = pydicom.dcmread(str(fp), stop_before_pixels=True)
                                if (hasattr(s, 'SeriesInstanceUID') and 
                                    (series_uid is None or s.SeriesInstanceUID == series_uid)):
                                    slices.append(s)
                            except Exception:
                                pass
                        return loader._extract_metadata(loader._sort_slices(slices))
            except Exception:
                continue
    
    raise ValueError(f"No valid DICOM series found in {dicom_dir}")


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) > 1:
        dicom_path = sys.argv[1]
        print(f"Loading DICOM series from: {dicom_path}")
        
        volume, metadata = load_dicom_series(dicom_path)
        
        print(f"\nVolume shape: {volume.shape}")
        print(f"Voxel spacing: {metadata.get_voxel_spacing()}")
        print(f"HU range: [{volume.min():.1f}, {volume.max():.1f}]")
        print(f"\nMetadata: {metadata.to_dict()}")
    else:
        print("Usage: python dicom_loader.py <dicom_directory>")
