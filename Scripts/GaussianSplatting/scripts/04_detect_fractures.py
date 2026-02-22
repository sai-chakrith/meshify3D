#!/usr/bin/env python
"""
Script 04: Detect Fractures

Detects and localizes fractures in cervical vertebrae using
annotation data or intensity-based analysis.

Usage:
    python 04_detect_fractures.py --input segmentation/ --annotations train.csv --output fractures/
"""

import argparse
from pathlib import Path
import sys
import json

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Detect and localize fractures in cervical vertebrae"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Input segmentation directory or volume path"
    )
    parser.add_argument(
        "--volume", "-v",
        type=str,
        default=None,
        help="CT volume for intensity-based detection"
    )
    parser.add_argument(
        "--annotations", "-a",
        type=str,
        default=None,
        help="RSNA annotations CSV file"
    )
    parser.add_argument(
        "--study-id",
        type=str,
        default=None,
        help="Study ID for annotation lookup"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output directory for fracture results"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="annotation",
        choices=["annotation", "intensity", "both"],
        help="Detection method"
    )
    parser.add_argument(
        "--generate-heatmap",
        action="store_true",
        help="Generate fracture heatmap"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/segmentation.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Fracture Detection")
    print("=" * 60)
    print(f"Input:  {input_path}")
    print(f"Output: {output_dir}")
    print(f"Method: {args.method}")
    print()
    
    # Import detection modules
    from src.fracture_detection import FractureDetector, FractureLocalizer
    
    # Initialize detector
    detector = FractureDetector()
    
    # Load annotation data if provided
    if args.annotations is not None:
        print("Loading annotations...")
        detector.load_annotations(args.annotations)
        print(f"Loaded annotations for {len(detector.annotations)} studies")
    
    # Determine study ID
    study_id = args.study_id
    if study_id is None:
        # Try to extract from path
        study_id = input_path.stem.split('_')[0]
    
    print(f"Study ID: {study_id}")
    
    # Detect fractures
    results = {}
    
    if args.method in ["annotation", "both"]:
        print("\nDetecting fractures from annotations...")
        
        try:
            result = detector.detect_from_annotations(study_id)
            results['annotation'] = result
            
            if result.has_fracture:
                print(f"  Fracture detected!")
                print(f"  Affected vertebrae: {result.affected_vertebrae}")
                print(f"  Overall confidence: {result.overall_confidence:.2f}")
            else:
                print("  No fracture detected")
        except Exception as e:
            print(f"  Error: {e}")
    
    if args.method in ["intensity", "both"] and args.volume is not None:
        print("\nDetecting fractures from intensity analysis...")
        
        import nibabel as nib
        
        # Load volume
        volume_nii = nib.load(args.volume)
        volume = volume_nii.get_fdata()
        
        # Load segmentation masks
        seg_dir = Path(args.input) / "individual"
        if not seg_dir.exists():
            seg_dir = Path(args.input)
        
        masks = {}
        for mask_file in seg_dir.glob("C*.nii.gz"):
            name = mask_file.stem.replace('.nii', '')
            mask_nii = nib.load(str(mask_file))
            masks[name] = mask_nii.get_fdata() > 0
        
        # Analyze intensity patterns
        result = detector.detect_from_intensity(volume, masks)
        results['intensity'] = result
        
        if result.has_fracture:
            print(f"  Potential fracture detected!")
            print(f"  Affected vertebrae: {result.affected_vertebrae}")
            for vertebra, conf in result.vertebra_confidences.items():
                if conf > 0.3:
                    print(f"    {vertebra}: {conf:.2f}")
    
    # Generate heatmap
    if args.generate_heatmap and args.volume is not None:
        print("\nGenerating fracture heatmap...")
        
        import nibabel as nib
        
        # Load data if not already loaded
        if 'volume_nii' not in dir():
            volume_nii = nib.load(args.volume)
            volume = volume_nii.get_fdata()
        
        if 'masks' not in dir():
            seg_dir = Path(args.input) / "individual"
            if not seg_dir.exists():
                seg_dir = Path(args.input)
            
            masks = {}
            for mask_file in seg_dir.glob("C*.nii.gz"):
                name = mask_file.stem.replace('.nii', '')
                mask_nii = nib.load(str(mask_file))
                masks[name] = mask_nii.get_fdata() > 0
        
        # Generate heatmap
        localizer = FractureLocalizer()
        heatmap = localizer.generate_heatmap(
            volume,
            masks,
            method="combined"
        )
        
        # Save heatmap
        heatmap_path = output_dir / "fracture_heatmap.nii.gz"
        heatmap_nii = nib.Nifti1Image(heatmap.astype(np.float32), volume_nii.affine)
        nib.save(heatmap_nii, str(heatmap_path))
        
        print(f"  Saved to {heatmap_path}")
    
    # Save results
    results_path = output_dir / "fracture_results.json"
    
    # Convert results to JSON-serializable format
    json_results = {}
    for method, result in results.items():
        json_results[method] = {
            'has_fracture': result.has_fracture,
            'affected_vertebrae': result.affected_vertebrae,
            'vertebra_confidences': {
                k: float(v) for k, v in result.vertebra_confidences.items()
            },
            'overall_confidence': float(result.overall_confidence),
            'study_id': result.study_id,
        }
    
    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\nResults saved to {results_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("Fracture Detection Summary")
    print("=" * 60)
    
    for method, result in results.items():
        print(f"\n{method.upper()} Method:")
        print(f"  Fracture detected: {result.has_fracture}")
        if result.has_fracture:
            print(f"  Affected vertebrae: {', '.join(result.affected_vertebrae)}")
            print(f"  Confidence: {result.overall_confidence:.2f}")
    
    print("\n" + "=" * 60)
    print("Detection complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
