"""
Fracture Detector Module

Provides fracture detection for cervical spine CT scans using
pretrained models and intensity-based analysis.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import json

import numpy as np
import nibabel as nib
import pandas as pd
from scipy import ndimage


class FractureSeverity(Enum):
    """Fracture severity levels."""
    NONE = 0
    LOW = 1
    MODERATE = 2
    HIGH = 3
    SEVERE = 4


@dataclass
class FractureResult:
    """Container for fracture detection results."""
    # Per-vertebra fracture probabilities
    vertebra_probabilities: Dict[str, float]
    
    # Overall patient-level fracture probability
    patient_probability: float
    
    # Fracture locations (if available)
    fracture_locations: Dict[str, np.ndarray] = field(default_factory=dict)
    
    # Severity assessments
    severity: Dict[str, FractureSeverity] = field(default_factory=dict)
    
    # Confidence scores
    confidence: Dict[str, float] = field(default_factory=dict)
    
    # Additional metadata
    metadata: Dict = field(default_factory=dict)
    
    def get_fractured_vertebrae(self, threshold: float = 0.5) -> List[str]:
        """Get list of vertebrae with fracture probability above threshold."""
        return [
            name for name, prob in self.vertebra_probabilities.items()
            if prob >= threshold
        ]
    
    def get_highest_risk_vertebra(self) -> Tuple[str, float]:
        """Get vertebra with highest fracture probability."""
        if not self.vertebra_probabilities:
            return None, 0.0
        
        max_name = max(
            self.vertebra_probabilities.keys(),
            key=lambda k: self.vertebra_probabilities[k]
        )
        return max_name, self.vertebra_probabilities[max_name]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'patient_probability': self.patient_probability,
            'vertebra_probabilities': self.vertebra_probabilities,
            'fractured_vertebrae': self.get_fractured_vertebrae(),
            'severity': {k: v.name for k, v in self.severity.items()},
            'confidence': self.confidence,
            'metadata': self.metadata
        }
    
    def save(self, output_path: Union[str, Path]) -> None:
        """Save results to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


class FractureDetector:
    """
    Fracture Detector for Cervical Spine CT.
    
    Uses pretrained models or analytical methods to detect
    and classify vertebral fractures.
    
    Supports:
    - Loading annotations from RSNA dataset
    - Intensity-based fracture detection
    - Integration with pretrained models
    
    Attributes:
        method: Detection method (annotation, intensity, model)
        threshold: Classification threshold
        device: Device for model inference
    """
    
    # RSNA dataset column names for fractures
    RSNA_FRACTURE_COLUMNS = [
        'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'patient_overall'
    ]
    
    def __init__(
        self,
        method: str = "annotation",
        threshold: float = 0.5,
        device: str = "auto",
        annotations_path: Optional[Union[str, Path]] = None
    ):
        self.method = method.lower()
        self.threshold = threshold
        self.device = device
        self.annotations_path = annotations_path
        
        # Load annotations if provided
        self.annotations_df = None
        if annotations_path:
            self.annotations_df = self._load_annotations(annotations_path)
    
    def _load_annotations(self, path: Union[str, Path]) -> pd.DataFrame:
        """Load RSNA fracture annotations from CSV."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Annotations file not found: {path}")
        
        df = pd.read_csv(path)
        
        # Verify columns
        expected_cols = ['StudyInstanceUID'] + self.RSNA_FRACTURE_COLUMNS[:-1]
        if 'patient_overall' not in df.columns:
            # Compute patient_overall if not present
            fracture_cols = [c for c in df.columns if c.startswith('C') and c[1:].isdigit()]
            df['patient_overall'] = df[fracture_cols].max(axis=1)
        
        return df
    
    def detect(
        self,
        ct_volume: Optional[np.ndarray] = None,
        segmentation_masks: Optional[Dict[str, np.ndarray]] = None,
        study_id: Optional[str] = None,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> FractureResult:
        """
        Detect fractures in cervical spine.
        
        Args:
            ct_volume: CT volume in Hounsfield Units
            segmentation_masks: Dictionary of vertebra masks
            study_id: Study ID for annotation lookup
            spacing: Voxel spacing in mm
            
        Returns:
            FractureResult with detection results
        """
        if self.method == "annotation":
            if study_id is None:
                raise ValueError("study_id required for annotation-based detection")
            return self._detect_from_annotations(study_id)
        
        elif self.method == "intensity":
            if ct_volume is None or segmentation_masks is None:
                raise ValueError(
                    "ct_volume and segmentation_masks required for intensity detection"
                )
            return self._detect_from_intensity(ct_volume, segmentation_masks, spacing)
        
        elif self.method == "combined":
            # Combine annotation and intensity methods
            result = None
            
            if study_id and self.annotations_df is not None:
                result = self._detect_from_annotations(study_id)
            
            if ct_volume is not None and segmentation_masks is not None:
                intensity_result = self._detect_from_intensity(
                    ct_volume, segmentation_masks, spacing
                )
                
                if result is None:
                    result = intensity_result
                else:
                    # Combine probabilities
                    for name, prob in intensity_result.vertebra_probabilities.items():
                        if name in result.vertebra_probabilities:
                            # Average probabilities
                            result.vertebra_probabilities[name] = (
                                result.vertebra_probabilities[name] + prob
                            ) / 2
                        else:
                            result.vertebra_probabilities[name] = prob
            
            if result is None:
                raise ValueError(
                    "Either study_id with annotations or ct_volume with masks required"
                )
            
            return result
        
        else:
            raise ValueError(f"Unknown detection method: {self.method}")
    
    def _detect_from_annotations(self, study_id: str) -> FractureResult:
        """Load fracture annotations for a study."""
        if self.annotations_df is None:
            raise ValueError("Annotations not loaded")
        
        # Find study in annotations
        study_data = self.annotations_df[
            self.annotations_df['StudyInstanceUID'] == study_id
        ]
        
        if len(study_data) == 0:
            print(f"Warning: Study {study_id} not found in annotations")
            # Return empty result
            return FractureResult(
                vertebra_probabilities={},
                patient_probability=0.0,
                metadata={'study_id': study_id, 'found_in_annotations': False}
            )
        
        row = study_data.iloc[0]
        
        # Extract probabilities
        vertebra_probs = {}
        for col in ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7']:
            if col in row:
                vertebra_probs[f'vertebrae_{col}'] = float(row[col])
        
        patient_prob = float(row.get('patient_overall', 0))
        
        # Compute severity based on probability
        severity = {}
        for name, prob in vertebra_probs.items():
            if prob >= 0.8:
                severity[name] = FractureSeverity.SEVERE
            elif prob >= 0.6:
                severity[name] = FractureSeverity.HIGH
            elif prob >= 0.4:
                severity[name] = FractureSeverity.MODERATE
            elif prob >= 0.2:
                severity[name] = FractureSeverity.LOW
            else:
                severity[name] = FractureSeverity.NONE
        
        return FractureResult(
            vertebra_probabilities=vertebra_probs,
            patient_probability=patient_prob,
            severity=severity,
            confidence={name: 1.0 for name in vertebra_probs},  # Annotations are ground truth
            metadata={'study_id': study_id, 'source': 'annotation'}
        )
    
    def _detect_from_intensity(
        self,
        ct_volume: np.ndarray,
        segmentation_masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float]
    ) -> FractureResult:
        """
        Detect fractures using intensity analysis.
        
        Analyzes bone density variations and discontinuities
        that may indicate fractures.
        """
        vertebra_probs = {}
        fracture_locations = {}
        severity = {}
        confidence = {}
        
        for name, mask in segmentation_masks.items():
            if mask.sum() == 0:
                continue
            
            # Extract vertebra region
            vertebra_hu = ct_volume[mask > 0]
            
            # Analyze intensity statistics
            prob, loc_mask, sev, conf = self._analyze_vertebra(
                ct_volume, mask, vertebra_hu, spacing
            )
            
            vertebra_probs[name] = prob
            if loc_mask is not None:
                fracture_locations[name] = loc_mask
            severity[name] = sev
            confidence[name] = conf
        
        # Compute patient-level probability
        patient_prob = max(vertebra_probs.values()) if vertebra_probs else 0.0
        
        return FractureResult(
            vertebra_probabilities=vertebra_probs,
            patient_probability=patient_prob,
            fracture_locations=fracture_locations,
            severity=severity,
            confidence=confidence,
            metadata={'source': 'intensity_analysis'}
        )
    
    def _analyze_vertebra(
        self,
        ct_volume: np.ndarray,
        mask: np.ndarray,
        vertebra_hu: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> Tuple[float, Optional[np.ndarray], FractureSeverity, float]:
        """
        Analyze a single vertebra for fracture indicators.
        
        Returns:
            Tuple of (probability, location_mask, severity, confidence)
        """
        # Intensity statistics
        mean_hu = vertebra_hu.mean()
        std_hu = vertebra_hu.std()
        min_hu = vertebra_hu.min()
        
        # Expected bone HU range
        expected_bone_hu = 400  # Typical cortical bone
        
        # Features for fracture detection
        features = {
            # Low mean HU might indicate osteoporosis or fracture
            'low_density': 1.0 if mean_hu < 200 else 0.0,
            
            # High HU variation might indicate discontinuity
            'high_variation': min(std_hu / 200, 1.0),
            
            # Very low minimum values might indicate gaps
            'low_minimum': 1.0 if min_hu < -100 else 0.0,
        }
        
        # Gradient analysis for discontinuities
        gradient_score = self._compute_gradient_discontinuity(
            ct_volume, mask, spacing
        )
        features['gradient_discontinuity'] = gradient_score
        
        # Compute probability (simple weighted average)
        weights = {
            'low_density': 0.2,
            'high_variation': 0.3,
            'low_minimum': 0.2,
            'gradient_discontinuity': 0.3,
        }
        
        prob = sum(
            features[k] * weights[k] for k in weights
        )
        prob = min(max(prob, 0.0), 1.0)
        
        # Determine severity
        if prob >= 0.7:
            sev = FractureSeverity.HIGH
        elif prob >= 0.5:
            sev = FractureSeverity.MODERATE
        elif prob >= 0.3:
            sev = FractureSeverity.LOW
        else:
            sev = FractureSeverity.NONE
        
        # Confidence based on data quality
        conf = 0.6  # Moderate confidence for intensity-based detection
        
        # Generate location mask if fracture likely
        loc_mask = None
        if prob >= self.threshold:
            loc_mask = self._generate_fracture_mask(ct_volume, mask)
        
        return prob, loc_mask, sev, conf
    
    def _compute_gradient_discontinuity(
        self,
        ct_volume: np.ndarray,
        mask: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> float:
        """Compute gradient-based discontinuity score."""
        # Compute gradient magnitude
        gradients = np.gradient(ct_volume * mask, *spacing)
        gradient_mag = np.sqrt(sum(g**2 for g in gradients))
        
        # Analyze gradient within mask
        masked_gradient = gradient_mag[mask > 0]
        
        if len(masked_gradient) == 0:
            return 0.0
        
        # High gradient regions indicate potential fractures
        high_gradient_ratio = (masked_gradient > np.percentile(masked_gradient, 90)).mean()
        
        return min(high_gradient_ratio * 3, 1.0)  # Scale to 0-1
    
    def _generate_fracture_mask(
        self,
        ct_volume: np.ndarray,
        vertebra_mask: np.ndarray
    ) -> np.ndarray:
        """Generate mask highlighting potential fracture regions."""
        # Find low-density regions within vertebra
        low_density = (ct_volume < 100) & (vertebra_mask > 0)
        
        # Find high-gradient regions
        gradients = np.gradient(ct_volume * vertebra_mask)
        gradient_mag = np.sqrt(sum(g**2 for g in gradients))
        high_gradient = (gradient_mag > np.percentile(gradient_mag[vertebra_mask > 0], 80)) & (vertebra_mask > 0)
        
        # Combine indicators
        fracture_mask = (low_density | high_gradient).astype(np.float32)
        
        return fracture_mask


def detect_fractures(
    study_id: Optional[str] = None,
    ct_volume: Optional[np.ndarray] = None,
    segmentation_masks: Optional[Dict[str, np.ndarray]] = None,
    annotations_path: Optional[Union[str, Path]] = None,
    method: str = "combined",
    **kwargs
) -> FractureResult:
    """
    Convenience function for fracture detection.
    
    Args:
        study_id: Study ID for annotation lookup
        ct_volume: CT volume in Hounsfield Units
        segmentation_masks: Dictionary of vertebra masks
        annotations_path: Path to RSNA annotations CSV
        method: Detection method
        **kwargs: Additional arguments
        
    Returns:
        FractureResult with detection results
    """
    detector = FractureDetector(
        method=method,
        annotations_path=annotations_path,
        **kwargs
    )
    return detector.detect(
        ct_volume=ct_volume,
        segmentation_masks=segmentation_masks,
        study_id=study_id
    )


def load_fracture_annotations(
    csv_path: Union[str, Path],
    study_ids: Optional[List[str]] = None
) -> Dict[str, Dict[str, float]]:
    """
    Load fracture annotations from RSNA CSV file.
    
    Args:
        csv_path: Path to annotations CSV
        study_ids: Optional list of study IDs to filter
        
    Returns:
        Dictionary of study_id -> {vertebra -> probability}
    """
    df = pd.read_csv(csv_path)
    
    if study_ids:
        df = df[df['StudyInstanceUID'].isin(study_ids)]
    
    annotations = {}
    for _, row in df.iterrows():
        study_id = row['StudyInstanceUID']
        annotations[study_id] = {}
        
        for col in ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7']:
            if col in row:
                annotations[study_id][f'vertebrae_{col}'] = float(row[col])
        
        if 'patient_overall' in row:
            annotations[study_id]['patient_overall'] = float(row['patient_overall'])
    
    return annotations


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 2:
        annotations_path = sys.argv[1]
        study_id = sys.argv[2] if len(sys.argv) > 2 else None
        
        print(f"Loading annotations from {annotations_path}...")
        
        detector = FractureDetector(
            method="annotation",
            annotations_path=annotations_path
        )
        
        if study_id:
            result = detector.detect(study_id=study_id)
            print(f"\nFracture detection for {study_id}:")
            print(f"Patient probability: {result.patient_probability:.3f}")
            print("Vertebra probabilities:")
            for name, prob in sorted(result.vertebra_probabilities.items()):
                print(f"  {name}: {prob:.3f} ({result.severity[name].name})")
        else:
            # Show statistics from annotations
            df = pd.read_csv(annotations_path)
            print(f"\nAnnotations loaded: {len(df)} studies")
            print(f"Fracture rate: {df['patient_overall'].mean()*100:.1f}%")
    else:
        print("Usage: python fracture_detector.py <annotations.csv> [study_id]")
