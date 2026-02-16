"""
Vertebrae Segmentor Module

Provides segmentation of vertebrae from CT volumes using
pretrained models (TotalSegmentator, MONAI).
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum

import numpy as np
import nibabel as nib


class SegmentationMethod(Enum):
    """Available segmentation methods."""
    TOTALSEGMENTATOR = "totalsegmentator"
    MONAI = "monai"
    THRESHOLD = "threshold"


@dataclass
class SegmentationResult:
    """Container for segmentation results."""
    combined_mask: np.ndarray
    vertebrae_masks: Dict[str, np.ndarray]
    vertebrae_labels: Dict[str, int]
    affine: np.ndarray
    spacing: Tuple[float, float, float]
    
    def get_cervical_mask(self) -> np.ndarray:
        """Get combined mask for cervical vertebrae (C1-C7)."""
        cervical_mask = np.zeros_like(self.combined_mask)
        for name, mask in self.vertebrae_masks.items():
            if name.startswith('C') or 'vertebrae_C' in name:
                cervical_mask = np.logical_or(cervical_mask, mask > 0)
        return cervical_mask.astype(np.float32)
    
    def save(self, output_dir: Union[str, Path]) -> None:
        """Save segmentation results to directory."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save combined mask
        combined_nii = nib.Nifti1Image(self.combined_mask, self.affine)
        nib.save(combined_nii, str(output_dir / "combined_segmentation.nii.gz"))
        
        # Save individual vertebrae
        for name, mask in self.vertebrae_masks.items():
            vertebra_nii = nib.Nifti1Image(mask, self.affine)
            nib.save(vertebra_nii, str(output_dir / f"{name}.nii.gz"))


# TotalSegmentator label mapping for spine structures
TOTALSEGMENTATOR_SPINE_LABELS = {
    # Cervical vertebrae
    'vertebrae_C1': 1,
    'vertebrae_C2': 2,
    'vertebrae_C3': 3,
    'vertebrae_C4': 4,
    'vertebrae_C5': 5,
    'vertebrae_C6': 6,
    'vertebrae_C7': 7,
    # Thoracic vertebrae
    'vertebrae_T1': 8,
    'vertebrae_T2': 9,
    'vertebrae_T3': 10,
    'vertebrae_T4': 11,
    'vertebrae_T5': 12,
    'vertebrae_T6': 13,
    'vertebrae_T7': 14,
    'vertebrae_T8': 15,
    'vertebrae_T9': 16,
    'vertebrae_T10': 17,
    'vertebrae_T11': 18,
    'vertebrae_T12': 19,
    # Lumbar vertebrae
    'vertebrae_L1': 20,
    'vertebrae_L2': 21,
    'vertebrae_L3': 22,
    'vertebrae_L4': 23,
    'vertebrae_L5': 24,
    # Sacrum
    'sacrum': 25,
    # Spinal cord
    'spinal_cord': 26,
}

# Cervical vertebrae subset
CERVICAL_VERTEBRAE = [
    'vertebrae_C1', 'vertebrae_C2', 'vertebrae_C3', 'vertebrae_C4',
    'vertebrae_C5', 'vertebrae_C6', 'vertebrae_C7'
]


class VertebraeSegmentor:
    """
    Vertebrae Segmentor using pretrained models.
    
    Supports TotalSegmentator for high-quality anatomical
    segmentation of spine structures.
    
    Attributes:
        method: Segmentation method to use
        fast: Use fast mode (lower resolution, faster inference)
        device: Device for inference (cuda, cpu, auto)
        target_structures: Specific structures to extract
    """
    
    def __init__(
        self,
        method: str = "totalsegmentator",
        fast: bool = False,
        device: str = "auto",
        target_structures: Optional[List[str]] = None,
        multilabel: bool = True
    ):
        self.method = SegmentationMethod(method.lower())
        self.fast = fast
        self.device = device
        self.target_structures = target_structures or CERVICAL_VERTEBRAE
        self.multilabel = multilabel
        
        # Verify TotalSegmentator is installed
        if self.method == SegmentationMethod.TOTALSEGMENTATOR:
            self._check_totalsegmentator()
    
    def _check_totalsegmentator(self) -> None:
        """Check if TotalSegmentator is installed and accessible."""
        try:
            import totalsegmentator
            print(f"TotalSegmentator version: {totalsegmentator.__version__}")
        except ImportError:
            raise ImportError(
                "TotalSegmentator is not installed. "
                "Install with: pip install TotalSegmentator"
            )
    
    def segment(
        self,
        input_path: Union[str, Path, np.ndarray],
        affine: Optional[np.ndarray] = None,
        output_dir: Optional[Union[str, Path]] = None
    ) -> SegmentationResult:
        """
        Segment vertebrae from CT volume.
        
        Args:
            input_path: Path to NIfTI file or numpy array
            affine: Affine matrix (required if input is numpy array)
            output_dir: Optional output directory for segmentation files
            
        Returns:
            SegmentationResult with masks and metadata
        """
        if self.method == SegmentationMethod.TOTALSEGMENTATOR:
            return self._segment_totalsegmentator(input_path, affine, output_dir)
        elif self.method == SegmentationMethod.THRESHOLD:
            return self._segment_threshold(input_path, affine)
        else:
            raise ValueError(f"Unsupported method: {self.method}")
    
    def _segment_totalsegmentator(
        self,
        input_path: Union[str, Path, np.ndarray],
        affine: Optional[np.ndarray] = None,
        output_dir: Optional[Union[str, Path]] = None
    ) -> SegmentationResult:
        """Segment using TotalSegmentator."""
        from totalsegmentator.python_api import totalsegmentator
        
        # Handle numpy array input
        if isinstance(input_path, np.ndarray):
            if affine is None:
                raise ValueError("Affine matrix required for numpy array input")
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as f:
                temp_input = f.name
                nii = nib.Nifti1Image(input_path, affine)
                nib.save(nii, temp_input)
        else:
            temp_input = str(input_path)
        
        # Create output directory
        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix='totalseg_')
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Running TotalSegmentator on {temp_input}...")
        print(f"Output directory: {output_dir}")
        
        try:
            # Run TotalSegmentator
            totalsegmentator(
                input=temp_input,
                output=str(output_dir),
                fast=self.fast,
                ml=self.multilabel,  # Multi-label output
                device=self.device if self.device != 'auto' else None,
                quiet=False
            )
            
            # Load results
            return self._load_totalsegmentator_results(output_dir, temp_input)
            
        finally:
            # Cleanup temporary input if created
            if isinstance(input_path, np.ndarray):
                os.unlink(temp_input)
    
    def _load_totalsegmentator_results(
        self,
        output_dir: Path,
        input_path: str
    ) -> SegmentationResult:
        """Load TotalSegmentator results from output directory."""
        # Load input for affine and spacing
        input_nii = nib.load(input_path)
        affine = input_nii.affine
        spacing = tuple(abs(affine[i, i]) for i in range(3))
        
        vertebrae_masks = {}
        combined_mask = None
        
        # Check for multi-label file
        multilabel_path = output_dir / "total.nii.gz"
        if multilabel_path.exists():
            # Load multi-label segmentation
            seg_nii = nib.load(str(multilabel_path))
            seg_data = seg_nii.get_fdata()
            
            # Extract individual vertebrae
            for name in self.target_structures:
                if name in TOTALSEGMENTATOR_SPINE_LABELS:
                    label_id = TOTALSEGMENTATOR_SPINE_LABELS[name]
                    mask = (seg_data == label_id).astype(np.float32)
                    if mask.sum() > 0:
                        vertebrae_masks[name] = mask
            
            # Combined mask for target structures
            combined_mask = np.zeros_like(seg_data)
            for name, mask in vertebrae_masks.items():
                combined_mask = np.maximum(combined_mask, mask)
        else:
            # Load individual files
            for name in self.target_structures:
                mask_path = output_dir / f"{name}.nii.gz"
                if mask_path.exists():
                    mask_nii = nib.load(str(mask_path))
                    mask = mask_nii.get_fdata().astype(np.float32)
                    if mask.sum() > 0:
                        vertebrae_masks[name] = mask
                        
                        if combined_mask is None:
                            combined_mask = np.zeros_like(mask)
                        combined_mask = np.maximum(combined_mask, mask)
        
        if combined_mask is None:
            raise ValueError("No vertebrae found in segmentation output")
        
        # Create label mapping
        vertebrae_labels = {
            name: i + 1 for i, name in enumerate(vertebrae_masks.keys())
        }
        
        return SegmentationResult(
            combined_mask=combined_mask,
            vertebrae_masks=vertebrae_masks,
            vertebrae_labels=vertebrae_labels,
            affine=affine,
            spacing=spacing
        )
    
    def _segment_threshold(
        self,
        input_path: Union[str, Path, np.ndarray],
        affine: Optional[np.ndarray] = None,
        bone_threshold: float = 200
    ) -> SegmentationResult:
        """Simple threshold-based segmentation (fallback)."""
        if isinstance(input_path, np.ndarray):
            volume = input_path
            if affine is None:
                affine = np.eye(4)
        else:
            nii = nib.load(str(input_path))
            volume = nii.get_fdata()
            affine = nii.affine
        
        # Simple bone thresholding
        bone_mask = (volume > bone_threshold).astype(np.float32)
        
        spacing = tuple(abs(affine[i, i]) for i in range(3))
        
        return SegmentationResult(
            combined_mask=bone_mask,
            vertebrae_masks={'bone': bone_mask},
            vertebrae_labels={'bone': 1},
            affine=affine,
            spacing=spacing
        )


def segment_vertebrae(
    input_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    method: str = "totalsegmentator",
    fast: bool = False,
    **kwargs
) -> SegmentationResult:
    """
    Convenience function for vertebrae segmentation.
    
    Args:
        input_path: Path to NIfTI file
        output_dir: Output directory for segmentation files
        method: Segmentation method
        fast: Use fast mode
        **kwargs: Additional arguments for VertebraeSegmentor
        
    Returns:
        SegmentationResult with masks and metadata
    """
    segmentor = VertebraeSegmentor(method=method, fast=fast, **kwargs)
    return segmentor.segment(input_path, output_dir=output_dir)


def segment_with_totalsegmentator(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    fast: bool = False,
    task: str = "total"
) -> Path:
    """
    Run TotalSegmentator via command line.
    
    Args:
        input_path: Path to input NIfTI file
        output_dir: Output directory for segmentation
        fast: Use fast mode
        task: Segmentation task
        
    Returns:
        Path to output directory
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        "TotalSegmentator",
        "-i", str(input_path),
        "-o", str(output_dir),
        "--ml",  # Multi-label output
    ]
    
    if fast:
        cmd.append("--fast")
    
    if task != "total":
        cmd.extend(["--task", task])
    
    print(f"Running: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"STDOUT: {result.stdout}")
        print(f"STDERR: {result.stderr}")
        raise RuntimeError(f"TotalSegmentator failed with return code {result.returncode}")
    
    return output_dir


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_dir = sys.argv[2]
        fast = "--fast" in sys.argv
        
        print(f"Segmenting {input_path}...")
        print(f"Fast mode: {fast}")
        
        result = segment_vertebrae(
            input_path,
            output_dir=output_dir,
            fast=fast
        )
        
        print(f"\nSegmentation complete!")
        print(f"Found {len(result.vertebrae_masks)} vertebrae:")
        for name in sorted(result.vertebrae_masks.keys()):
            mask = result.vertebrae_masks[name]
            print(f"  {name}: {int(mask.sum())} voxels")
        
        result.save(output_dir)
        print(f"\nResults saved to {output_dir}")
    else:
        print("Usage: python vertebrae_segmentor.py <input.nii.gz> <output_dir> [--fast]")
