#!/usr/bin/env python
"""
Script 03: Segment Vertebrae

Segments cervical vertebrae (C1-C7) using TotalSegmentator.

Usage:
    python 03_segment_vertebrae.py --input volume.nii.gz --output segmentation.nii.gz
"""

import argparse
from pathlib import Path
import sys

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Segment cervical vertebrae using TotalSegmentator"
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
        help="Output directory for segmentation masks"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="vertebrae_body",
        choices=["total", "vertebrae_body", "fast"],
        help="TotalSegmentator task"
    )
    parser.add_argument(
        "--postprocess",
        action="store_true",
        default=True,
        help="Apply postprocessing to masks"
    )
    parser.add_argument(
        "--export-individual",
        action="store_true",
        default=True,
        help="Export individual vertebra masks"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="gpu",
        choices=["gpu", "cpu"],
        help="Device for inference"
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
    print("Vertebrae Segmentation")
    print("=" * 60)
    print(f"Input:  {input_path}")
    print(f"Output: {output_dir}")
    print(f"Task:   {args.task}")
    print()
    
    # Load volume
    import nibabel as nib
    
    print("Loading volume...")
    nii = nib.load(str(input_path))
    
    print(f"Shape: {nii.shape}")
    print(f"Data type: {nii.get_data_dtype()}")
    
    # Import segmentation modules
    from src.segmentation import VertebraeSegmentor, SegmentationPostprocessor
    
    # Run segmentation
    print(f"\nRunning TotalSegmentator ({args.task})...")
    
    segmentor = VertebraeSegmentor(
        task=args.task,
        device=args.device
    )
    
    results = segmentor.segment_file(input_path, output_dir)
    
    print(f"\nSegmented vertebrae: {list(results['vertebrae'].keys())}")
    
    # Postprocess
    if args.postprocess:
        print("\nApplying postprocessing...")
        
        postprocessor = SegmentationPostprocessor(
            min_component_size=500,
            fill_holes=True,
            smooth=True
        )
        
        for name, mask_path in results['vertebrae'].items():
            mask_nii = nib.load(str(mask_path))
            mask = mask_nii.get_fdata() > 0
            
            # Clean mask
            cleaned = postprocessor.process(mask)
            
            # Save
            cleaned_nii = nib.Nifti1Image(
                cleaned.astype(np.uint8),
                mask_nii.affine
            )
            nib.save(cleaned_nii, str(mask_path))
            
            print(f"  Processed {name}: {mask.sum()} -> {cleaned.sum()} voxels")
    
    # Export individual masks
    if args.export_individual:
        individual_dir = output_dir / "individual"
        individual_dir.mkdir(exist_ok=True)
        
        print(f"\nExporting individual masks to {individual_dir}")
        
        for name, mask_path in results['vertebrae'].items():
            dest = individual_dir / f"{name}.nii.gz"
            if mask_path != dest:
                import shutil
                shutil.copy(mask_path, dest)
    
    # Save combined mask
    combined_path = output_dir / "combined_vertebrae.nii.gz"
    print(f"\nSaving combined mask to {combined_path}")
    
    # Load all masks and combine
    combined_mask = np.zeros(nii.shape, dtype=np.uint8)
    
    for i, (name, mask_path) in enumerate(results['vertebrae'].items(), 1):
        mask_nii = nib.load(str(mask_path))
        mask = mask_nii.get_fdata() > 0
        combined_mask[mask] = i
    
    combined_nii = nib.Nifti1Image(combined_mask, nii.affine)
    nib.save(combined_nii, str(combined_path))
    
    # Summary
    print("\n" + "=" * 60)
    print("Segmentation Summary")
    print("=" * 60)
    
    total_voxels = 0
    for name, mask_path in results['vertebrae'].items():
        mask_nii = nib.load(str(mask_path))
        mask = mask_nii.get_fdata() > 0
        voxel_count = mask.sum()
        total_voxels += voxel_count
        
        # Compute volume in mm³
        voxel_size = np.prod(np.abs(np.diag(nii.affine)[:3]))
        volume_mm3 = voxel_count * voxel_size
        
        print(f"  {name}: {voxel_count:,} voxels ({volume_mm3/1000:.2f} cm³)")
    
    print(f"\nTotal: {total_voxels:,} voxels")
    print("\n" + "=" * 60)
    print("Segmentation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
