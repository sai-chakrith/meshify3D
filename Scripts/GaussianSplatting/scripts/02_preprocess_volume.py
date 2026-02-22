#!/usr/bin/env python
"""
Script 02: Preprocess NIfTI Volumes

Applies preprocessing pipeline:
- HU windowing for bone visualization
- Resampling to isotropic resolution
- Intensity normalization
- ROI cropping (optional)

Usage:
    python 02_preprocess_volume.py --input volume.nii.gz --output processed.nii.gz
"""

import argparse
from pathlib import Path
import sys

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess NIfTI volumes for spine analysis"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Input NIfTI file path"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output NIfTI file path"
    )
    parser.add_argument(
        "--window", "-w",
        type=str,
        default="bone",
        choices=["bone", "soft_tissue", "spine", "custom"],
        help="HU window preset"
    )
    parser.add_argument(
        "--window-center",
        type=float,
        default=None,
        help="Custom window center (HU)"
    )
    parser.add_argument(
        "--window-width",
        type=float,
        default=None,
        help="Custom window width (HU)"
    )
    parser.add_argument(
        "--target-spacing",
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        help="Target spacing (z, y, x) in mm"
    )
    parser.add_argument(
        "--normalize",
        type=str,
        default="minmax",
        choices=["minmax", "zscore", "percentile", "none"],
        help="Normalization method"
    )
    parser.add_argument(
        "--crop-roi",
        action="store_true",
        help="Crop to cervical spine ROI"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/preprocessing.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Volume Preprocessing")
    print("=" * 60)
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print()
    
    # Load volume
    import nibabel as nib
    
    print("Loading volume...")
    nii = nib.load(str(input_path))
    volume = nii.get_fdata()
    affine = nii.affine
    
    original_spacing = tuple(abs(affine[i, i]) for i in range(3))
    print(f"Original shape: {volume.shape}")
    print(f"Original spacing: {original_spacing}")
    
    # Import preprocessing modules
    from src.preprocessing import (
        HUWindowing, HUWindowPreset,
        VolumeResampler,
        IntensityNormalizer,
        ROICropper
    )
    
    # Apply HU windowing
    print(f"\nApplying HU windowing ({args.window})...")
    
    if args.window == "bone":
        preset = HUWindowPreset.BONE
    elif args.window == "soft_tissue":
        preset = HUWindowPreset.SOFT_TISSUE
    elif args.window == "spine":
        preset = HUWindowPreset.SPINE
    else:
        preset = None
    
    windowing = HUWindowing()
    
    if preset is not None:
        volume = windowing.apply_preset(volume, preset)
    else:
        volume = windowing.apply_window(
            volume,
            center=args.window_center or 400,
            width=args.window_width or 1800
        )
    
    print(f"Value range after windowing: [{volume.min():.2f}, {volume.max():.2f}]")
    
    # Resample to isotropic
    target_spacing = tuple(args.target_spacing)
    
    if target_spacing != (1.0, 1.0, 1.0) or original_spacing != target_spacing:
        print(f"\nResampling to {target_spacing} mm...")
        
        resampler = VolumeResampler(target_spacing=target_spacing)
        volume, new_affine = resampler.resample(volume, affine)
        affine = new_affine
        
        print(f"New shape: {volume.shape}")
    
    # Normalize intensity
    if args.normalize != "none":
        print(f"\nNormalizing ({args.normalize})...")
        
        normalizer = IntensityNormalizer(method=args.normalize)
        volume = normalizer.normalize(volume)
        
        print(f"Value range after normalization: [{volume.min():.2f}, {volume.max():.2f}]")
    
    # Crop to ROI
    if args.crop_roi:
        print("\nCropping to cervical spine ROI...")
        
        cropper = ROICropper()
        volume, bbox, new_origin = cropper.crop_cervical_spine(volume)
        
        # Update affine origin
        affine[:3, 3] += np.array([
            bbox[0] * affine[0, 0],
            bbox[2] * affine[1, 1],
            bbox[4] * affine[2, 2]
        ])
        
        print(f"Cropped shape: {volume.shape}")
        print(f"Bounding box: {bbox}")
    
    # Save
    print(f"\nSaving to {output_path}...")
    
    nii_out = nib.Nifti1Image(volume.astype(np.float32), affine)
    nib.save(nii_out, str(output_path))
    
    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
