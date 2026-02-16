"""
Hounsfield Unit (HU) Windowing Module

Provides utilities for CT intensity windowing and normalization
specific to spine and bone imaging.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple, Union

import numpy as np


class WindowPreset(Enum):
    """Predefined CT window presets."""
    BONE = "bone"
    SOFT_TISSUE = "soft_tissue"
    SPINE = "spine"
    BRAIN = "brain"
    LUNG = "lung"
    ABDOMEN = "abdomen"
    LIVER = "liver"
    MEDIASTINUM = "mediastinum"


@dataclass
class CTWindow:
    """CT window parameters."""
    window_width: float
    window_level: float
    name: str = "custom"
    
    @property
    def min_hu(self) -> float:
        """Get minimum HU value for this window."""
        return self.window_level - self.window_width / 2
    
    @property
    def max_hu(self) -> float:
        """Get maximum HU value for this window."""
        return self.window_level + self.window_width / 2
    
    def __repr__(self) -> str:
        return f"CTWindow({self.name}: W={self.window_width}, L={self.window_level})"


# Standard CT window presets
WINDOW_PRESETS: Dict[WindowPreset, CTWindow] = {
    WindowPreset.BONE: CTWindow(1800, 400, "bone"),
    WindowPreset.SOFT_TISSUE: CTWindow(350, 50, "soft_tissue"),
    WindowPreset.SPINE: CTWindow(2000, 300, "spine"),
    WindowPreset.BRAIN: CTWindow(80, 40, "brain"),
    WindowPreset.LUNG: CTWindow(1500, -600, "lung"),
    WindowPreset.ABDOMEN: CTWindow(400, 50, "abdomen"),
    WindowPreset.LIVER: CTWindow(150, 30, "liver"),
    WindowPreset.MEDIASTINUM: CTWindow(350, 50, "mediastinum"),
}


class HUWindowing:
    """
    Hounsfield Unit Windowing for CT Images.
    
    Applies window/level transformations to CT data for
    optimal visualization of different tissue types.
    
    Attributes:
        window: CTWindow object with width and level
        output_range: Output intensity range after windowing
        clip: Whether to clip values outside window
    """
    
    # Standard HU values for reference
    HU_AIR = -1000
    HU_WATER = 0
    HU_FAT = -100
    HU_MUSCLE = 40
    HU_BLOOD = 40
    HU_SOFT_TISSUE = 50
    HU_BONE_TRABECULAR = 300
    HU_BONE_CORTICAL = 1000
    HU_METAL = 3000
    
    def __init__(
        self,
        window: Optional[Union[CTWindow, WindowPreset, str]] = None,
        window_width: Optional[float] = None,
        window_level: Optional[float] = None,
        output_range: Tuple[float, float] = (0.0, 1.0),
        clip: bool = True
    ):
        """
        Initialize HU windowing.
        
        Args:
            window: CTWindow, WindowPreset enum, or preset name string
            window_width: Custom window width (overrides preset)
            window_level: Custom window level (overrides preset)
            output_range: Output intensity range (min, max)
            clip: Whether to clip values outside window range
        """
        self.output_range = output_range
        self.clip = clip
        
        # Determine window settings
        if window_width is not None and window_level is not None:
            self.window = CTWindow(window_width, window_level, "custom")
        elif window is not None:
            if isinstance(window, CTWindow):
                self.window = window
            elif isinstance(window, WindowPreset):
                self.window = WINDOW_PRESETS[window]
            elif isinstance(window, str):
                preset = WindowPreset(window.lower())
                self.window = WINDOW_PRESETS[preset]
            else:
                raise ValueError(f"Invalid window type: {type(window)}")
        else:
            # Default to bone window for spine imaging
            self.window = WINDOW_PRESETS[WindowPreset.BONE]
    
    def apply(
        self,
        volume: np.ndarray,
        inplace: bool = False
    ) -> np.ndarray:
        """
        Apply windowing to a CT volume.
        
        Args:
            volume: CT volume in Hounsfield Units
            inplace: Whether to modify volume in place
            
        Returns:
            Windowed volume with values in output_range
        """
        if not inplace:
            volume = volume.copy()
        
        # Get window bounds
        min_hu = self.window.min_hu
        max_hu = self.window.max_hu
        
        # Apply windowing
        if self.clip:
            volume = np.clip(volume, min_hu, max_hu)
        
        # Normalize to output range
        out_min, out_max = self.output_range
        volume = (volume - min_hu) / (max_hu - min_hu)  # 0-1
        volume = volume * (out_max - out_min) + out_min
        
        return volume
    
    def apply_multiple(
        self,
        volume: np.ndarray,
        windows: list
    ) -> Dict[str, np.ndarray]:
        """
        Apply multiple windows to create different visualizations.
        
        Args:
            volume: CT volume in Hounsfield Units
            windows: List of window presets or CTWindow objects
            
        Returns:
            Dictionary of window_name -> windowed_volume
        """
        results = {}
        
        for window in windows:
            windower = HUWindowing(window=window, output_range=self.output_range)
            windowed = windower.apply(volume)
            results[windower.window.name] = windowed
        
        return results
    
    @staticmethod
    def to_8bit(
        volume: np.ndarray,
        window: Optional[CTWindow] = None
    ) -> np.ndarray:
        """
        Convert CT volume to 8-bit image with windowing.
        
        Args:
            volume: CT volume in Hounsfield Units
            window: CTWindow to apply (bone if None)
            
        Returns:
            8-bit volume (0-255)
        """
        windower = HUWindowing(
            window=window or WindowPreset.BONE,
            output_range=(0, 255)
        )
        return windower.apply(volume).astype(np.uint8)
    
    @staticmethod
    def segment_by_hu(
        volume: np.ndarray,
        min_hu: float,
        max_hu: float
    ) -> np.ndarray:
        """
        Create binary mask based on HU thresholds.
        
        Args:
            volume: CT volume in Hounsfield Units
            min_hu: Minimum HU threshold
            max_hu: Maximum HU threshold
            
        Returns:
            Binary mask (1 where HU in range, 0 otherwise)
        """
        return ((volume >= min_hu) & (volume <= max_hu)).astype(np.float32)
    
    def segment_bone(
        self,
        volume: np.ndarray,
        threshold: float = 200
    ) -> np.ndarray:
        """
        Segment bone tissue using HU thresholding.
        
        Args:
            volume: CT volume in Hounsfield Units
            threshold: Minimum HU for bone (default 200)
            
        Returns:
            Binary bone mask
        """
        return (volume >= threshold).astype(np.float32)
    
    def segment_soft_tissue(
        self,
        volume: np.ndarray,
        min_hu: float = -100,
        max_hu: float = 200
    ) -> np.ndarray:
        """
        Segment soft tissue using HU thresholding.
        
        Args:
            volume: CT volume in Hounsfield Units
            min_hu: Minimum HU for soft tissue
            max_hu: Maximum HU for soft tissue
            
        Returns:
            Binary soft tissue mask
        """
        return self.segment_by_hu(volume, min_hu, max_hu)
    
    def get_tissue_statistics(
        self,
        volume: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute HU statistics for different tissue types.
        
        Args:
            volume: CT volume in Hounsfield Units
            
        Returns:
            Dictionary with tissue statistics
        """
        tissues = {
            "air": (-1024, -950),
            "fat": (-150, -50),
            "soft_tissue": (-50, 100),
            "muscle": (10, 80),
            "trabecular_bone": (100, 500),
            "cortical_bone": (500, 2000),
        }
        
        stats = {}
        for tissue_name, (min_hu, max_hu) in tissues.items():
            mask = self.segment_by_hu(volume, min_hu, max_hu)
            tissue_values = volume[mask > 0]
            
            if len(tissue_values) > 0:
                stats[tissue_name] = {
                    "count": int(mask.sum()),
                    "volume_ratio": float(mask.mean()),
                    "mean_hu": float(tissue_values.mean()),
                    "std_hu": float(tissue_values.std()),
                    "min_hu": float(tissue_values.min()),
                    "max_hu": float(tissue_values.max()),
                }
            else:
                stats[tissue_name] = {
                    "count": 0,
                    "volume_ratio": 0.0,
                    "mean_hu": 0.0,
                    "std_hu": 0.0,
                    "min_hu": 0.0,
                    "max_hu": 0.0,
                }
        
        return stats


def apply_bone_window(
    volume: np.ndarray,
    output_range: Tuple[float, float] = (0.0, 1.0)
) -> np.ndarray:
    """
    Apply bone window to CT volume.
    
    Args:
        volume: CT volume in Hounsfield Units
        output_range: Output intensity range
        
    Returns:
        Windowed volume
    """
    windower = HUWindowing(
        window=WindowPreset.BONE,
        output_range=output_range
    )
    return windower.apply(volume)


def apply_soft_tissue_window(
    volume: np.ndarray,
    output_range: Tuple[float, float] = (0.0, 1.0)
) -> np.ndarray:
    """
    Apply soft tissue window to CT volume.
    
    Args:
        volume: CT volume in Hounsfield Units
        output_range: Output intensity range
        
    Returns:
        Windowed volume
    """
    windower = HUWindowing(
        window=WindowPreset.SOFT_TISSUE,
        output_range=output_range
    )
    return windower.apply(volume)


def apply_spine_window(
    volume: np.ndarray,
    output_range: Tuple[float, float] = (0.0, 1.0)
) -> np.ndarray:
    """
    Apply spine-optimized window to CT volume.
    
    Args:
        volume: CT volume in Hounsfield Units
        output_range: Output intensity range
        
    Returns:
        Windowed volume
    """
    windower = HUWindowing(
        window=WindowPreset.SPINE,
        output_range=output_range
    )
    return windower.apply(volume)


def create_composite_window(
    volume: np.ndarray,
    bone_weight: float = 0.7,
    soft_tissue_weight: float = 0.3
) -> np.ndarray:
    """
    Create composite visualization combining bone and soft tissue windows.
    
    Args:
        volume: CT volume in Hounsfield Units
        bone_weight: Weight for bone window (0-1)
        soft_tissue_weight: Weight for soft tissue window (0-1)
        
    Returns:
        Composite windowed volume
    """
    bone = apply_bone_window(volume)
    soft = apply_soft_tissue_window(volume)
    
    # Normalize weights
    total = bone_weight + soft_tissue_weight
    bone_weight /= total
    soft_tissue_weight /= total
    
    return bone * bone_weight + soft * soft_tissue_weight


if __name__ == "__main__":
    # Example usage with test data
    import nibabel as nib
    import sys
    
    if len(sys.argv) > 1:
        # Load NIfTI file
        nii_path = sys.argv[1]
        print(f"Loading {nii_path}...")
        
        nii = nib.load(nii_path)
        volume = nii.get_fdata().astype(np.float32)
        
        print(f"Volume shape: {volume.shape}")
        print(f"HU range: [{volume.min():.1f}, {volume.max():.1f}]")
        
        # Apply bone window
        windower = HUWindowing(window=WindowPreset.BONE)
        print(f"\nApplying window: {windower.window}")
        
        windowed = windower.apply(volume)
        print(f"Windowed range: [{windowed.min():.3f}, {windowed.max():.3f}]")
        
        # Get tissue statistics
        print("\nTissue statistics:")
        stats = windower.get_tissue_statistics(volume)
        for tissue, tissue_stats in stats.items():
            if tissue_stats["count"] > 0:
                print(f"  {tissue}: {tissue_stats['volume_ratio']*100:.1f}% "
                      f"(mean HU: {tissue_stats['mean_hu']:.1f})")
    else:
        print("Usage: python hu_windowing.py <nifti_file>")
        print("\nAvailable window presets:")
        for preset, window in WINDOW_PRESETS.items():
            print(f"  {preset.value}: W={window.window_width}, L={window.window_level}")
