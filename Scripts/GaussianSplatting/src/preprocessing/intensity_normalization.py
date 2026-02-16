"""
Intensity Normalization Module

Provides utilities for normalizing CT intensity values
for neural network input and visualization.
"""

from enum import Enum
from typing import Optional, Tuple, Dict

import numpy as np


class NormalizationMethod(Enum):
    """Available normalization methods."""
    MINMAX = "minmax"
    ZSCORE = "zscore"
    PERCENTILE = "percentile"
    HISTOGRAM = "histogram"
    WINDOW = "window"


class IntensityNormalizer:
    """
    Intensity Normalizer for CT volumes.
    
    Provides multiple normalization methods suitable for
    medical imaging and neural network training.
    
    Attributes:
        method: Normalization method to use
        output_range: Output intensity range for minmax normalization
        clip_outliers: Whether to clip outlier values
        clip_percentiles: Percentile values for outlier clipping
    """
    
    def __init__(
        self,
        method: str = "minmax",
        output_range: Tuple[float, float] = (0.0, 1.0),
        clip_outliers: bool = True,
        clip_percentiles: Tuple[float, float] = (0.5, 99.5)
    ):
        self.method = NormalizationMethod(method.lower())
        self.output_range = output_range
        self.clip_outliers = clip_outliers
        self.clip_percentiles = clip_percentiles
        
        # Store normalization parameters for inverse transform
        self._params: Dict = {}
    
    def fit(self, volume: np.ndarray, mask: Optional[np.ndarray] = None) -> 'IntensityNormalizer':
        """
        Compute normalization parameters from volume.
        
        Args:
            volume: 3D numpy array
            mask: Optional binary mask to compute statistics only within mask
            
        Returns:
            self for method chaining
        """
        # Get values to compute statistics on
        if mask is not None:
            values = volume[mask > 0]
        else:
            values = volume.ravel()
        
        if self.method == NormalizationMethod.MINMAX:
            if self.clip_outliers:
                self._params['min'] = np.percentile(values, self.clip_percentiles[0])
                self._params['max'] = np.percentile(values, self.clip_percentiles[1])
            else:
                self._params['min'] = values.min()
                self._params['max'] = values.max()
        
        elif self.method == NormalizationMethod.ZSCORE:
            self._params['mean'] = values.mean()
            self._params['std'] = values.std()
        
        elif self.method == NormalizationMethod.PERCENTILE:
            self._params['p1'] = np.percentile(values, self.clip_percentiles[0])
            self._params['p99'] = np.percentile(values, self.clip_percentiles[1])
        
        elif self.method == NormalizationMethod.HISTOGRAM:
            # Compute histogram for histogram matching
            self._params['histogram'], self._params['bin_edges'] = np.histogram(
                values, bins=256
            )
        
        return self
    
    def transform(
        self,
        volume: np.ndarray,
        inplace: bool = False
    ) -> np.ndarray:
        """
        Apply normalization to volume.
        
        Args:
            volume: 3D numpy array
            inplace: Whether to modify volume in place
            
        Returns:
            Normalized volume
        """
        if not inplace:
            volume = volume.copy()
        
        if self.method == NormalizationMethod.MINMAX:
            return self._minmax_normalize(volume)
        
        elif self.method == NormalizationMethod.ZSCORE:
            return self._zscore_normalize(volume)
        
        elif self.method == NormalizationMethod.PERCENTILE:
            return self._percentile_normalize(volume)
        
        elif self.method == NormalizationMethod.HISTOGRAM:
            return self._histogram_normalize(volume)
        
        return volume
    
    def fit_transform(
        self,
        volume: np.ndarray,
        mask: Optional[np.ndarray] = None,
        inplace: bool = False
    ) -> np.ndarray:
        """
        Fit parameters and transform volume in one step.
        
        Args:
            volume: 3D numpy array
            mask: Optional binary mask for computing statistics
            inplace: Whether to modify volume in place
            
        Returns:
            Normalized volume
        """
        self.fit(volume, mask)
        return self.transform(volume, inplace)
    
    def inverse_transform(
        self,
        volume: np.ndarray,
        inplace: bool = False
    ) -> np.ndarray:
        """
        Apply inverse normalization.
        
        Args:
            volume: Normalized 3D numpy array
            inplace: Whether to modify volume in place
            
        Returns:
            Volume in original intensity range
        """
        if not inplace:
            volume = volume.copy()
        
        if self.method == NormalizationMethod.MINMAX:
            out_min, out_max = self.output_range
            in_min, in_max = self._params['min'], self._params['max']
            
            volume = (volume - out_min) / (out_max - out_min)  # 0-1
            volume = volume * (in_max - in_min) + in_min
        
        elif self.method == NormalizationMethod.ZSCORE:
            volume = volume * self._params['std'] + self._params['mean']
        
        return volume
    
    def _minmax_normalize(self, volume: np.ndarray) -> np.ndarray:
        """Min-max normalization."""
        in_min = self._params.get('min', volume.min())
        in_max = self._params.get('max', volume.max())
        out_min, out_max = self.output_range
        
        # Clip to range
        volume = np.clip(volume, in_min, in_max)
        
        # Normalize
        volume = (volume - in_min) / (in_max - in_min + 1e-8)  # 0-1
        volume = volume * (out_max - out_min) + out_min
        
        return volume
    
    def _zscore_normalize(self, volume: np.ndarray) -> np.ndarray:
        """Z-score (standard) normalization."""
        mean = self._params.get('mean', volume.mean())
        std = self._params.get('std', volume.std())
        
        return (volume - mean) / (std + 1e-8)
    
    def _percentile_normalize(self, volume: np.ndarray) -> np.ndarray:
        """Percentile-based normalization."""
        p_low = self._params.get('p1', np.percentile(volume, self.clip_percentiles[0]))
        p_high = self._params.get('p99', np.percentile(volume, self.clip_percentiles[1]))
        out_min, out_max = self.output_range
        
        # Clip to percentile range
        volume = np.clip(volume, p_low, p_high)
        
        # Normalize
        volume = (volume - p_low) / (p_high - p_low + 1e-8)
        volume = volume * (out_max - out_min) + out_min
        
        return volume
    
    def _histogram_normalize(self, volume: np.ndarray) -> np.ndarray:
        """Histogram equalization."""
        # Flatten volume
        original_shape = volume.shape
        flat = volume.ravel()
        
        # Compute histogram
        hist, bin_edges = np.histogram(flat, bins=256)
        
        # Compute CDF
        cdf = hist.cumsum()
        cdf = cdf / cdf[-1]  # Normalize to 0-1
        
        # Map values
        normalized = np.interp(flat, bin_edges[:-1], cdf)
        
        out_min, out_max = self.output_range
        normalized = normalized * (out_max - out_min) + out_min
        
        return normalized.reshape(original_shape)
    
    def get_params(self) -> Dict:
        """Get computed normalization parameters."""
        return self._params.copy()
    
    def set_params(self, params: Dict) -> None:
        """Set normalization parameters manually."""
        self._params = params.copy()


def normalize_intensity(
    volume: np.ndarray,
    method: str = "minmax",
    output_range: Tuple[float, float] = (0.0, 1.0),
    clip_outliers: bool = True,
    mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Convenience function for intensity normalization.
    
    Args:
        volume: 3D numpy array
        method: Normalization method (minmax, zscore, percentile)
        output_range: Output intensity range
        clip_outliers: Whether to clip outlier values
        mask: Optional mask for computing statistics
        
    Returns:
        Normalized volume
    """
    normalizer = IntensityNormalizer(
        method=method,
        output_range=output_range,
        clip_outliers=clip_outliers
    )
    return normalizer.fit_transform(volume, mask)


def normalize_ct_for_network(
    volume: np.ndarray,
    hu_min: float = -1024,
    hu_max: float = 3071,
    output_range: Tuple[float, float] = (0.0, 1.0)
) -> np.ndarray:
    """
    Normalize CT volume with fixed HU range for network input.
    
    Uses the standard HU range for CT images to ensure consistent
    normalization across different scans.
    
    Args:
        volume: CT volume in Hounsfield Units
        hu_min: Minimum HU value (default: -1024)
        hu_max: Maximum HU value (default: 3071)
        output_range: Output intensity range
        
    Returns:
        Normalized volume
    """
    out_min, out_max = output_range
    
    # Clip to HU range
    volume = np.clip(volume, hu_min, hu_max)
    
    # Normalize to output range
    volume = (volume - hu_min) / (hu_max - hu_min)
    volume = volume * (out_max - out_min) + out_min
    
    return volume


def normalize_for_bone(
    volume: np.ndarray,
    output_range: Tuple[float, float] = (0.0, 1.0)
) -> np.ndarray:
    """
    Normalize CT volume optimized for bone visualization.
    
    Uses bone-specific HU range for normalization.
    
    Args:
        volume: CT volume in Hounsfield Units
        output_range: Output intensity range
        
    Returns:
        Normalized volume
    """
    # Bone window: W=1800, L=400 -> min=-500, max=1300
    hu_min = -500
    hu_max = 1300
    
    return normalize_ct_for_network(volume, hu_min, hu_max, output_range)


if __name__ == "__main__":
    import sys
    import nibabel as nib
    
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        method = sys.argv[3] if len(sys.argv) > 3 else "minmax"
        
        print(f"Loading {input_path}...")
        nii = nib.load(input_path)
        volume = nii.get_fdata().astype(np.float32)
        
        print(f"Original range: [{volume.min():.1f}, {volume.max():.1f}]")
        
        # Normalize
        print(f"Applying {method} normalization...")
        normalizer = IntensityNormalizer(method=method)
        normalized = normalizer.fit_transform(volume)
        
        print(f"Normalized range: [{normalized.min():.4f}, {normalized.max():.4f}]")
        
        # Save
        nii_out = nib.Nifti1Image(normalized, nii.affine)
        nib.save(nii_out, output_path)
        print(f"Saved to {output_path}")
        
    else:
        print("Usage: python intensity_normalization.py <input.nii.gz> <output.nii.gz> [method]")
        print("Methods: minmax, zscore, percentile, histogram")
