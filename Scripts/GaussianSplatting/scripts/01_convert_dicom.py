#!/usr/bin/env python
"""
Script 01: Convert DICOM to NIfTI

Converts DICOM series to NIfTI format for processing.
Handles RSNA Cervical Spine dataset structure.

Usage:
    python 01_convert_dicom.py --input /path/to/dicom --output /path/to/output
"""

import argparse
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Convert DICOM series to NIfTI format"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Path to DICOM directory (study or patient folder)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output directory for NIfTI files"
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="Process all studies recursively"
    )
    parser.add_argument(
        "--gzip", "-z",
        action="store_true",
        default=True,
        help="Compress output with gzip"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/preprocessing.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("DICOM to NIfTI Conversion")
    print("=" * 60)
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print()
    
    # Import converter
    from src.preprocessing import DICOMToNIfTIConverter, DICOMLoader
    
    converter = DICOMToNIfTIConverter(
        output_dir=output_dir,
        gzip=args.gzip
    )
    
    if args.recursive:
        # Find all DICOM directories
        dicom_dirs = []
        for path in input_dir.rglob("*"):
            if path.is_dir():
                # Check if directory contains DICOM files
                dcm_files = list(path.glob("*.dcm")) + list(path.glob("*.DCM"))
                if len(dcm_files) > 10:  # Likely a series
                    dicom_dirs.append(path)
        
        print(f"Found {len(dicom_dirs)} DICOM directories")
        
        for i, dicom_dir in enumerate(dicom_dirs):
            print(f"\n[{i+1}/{len(dicom_dirs)}] Processing {dicom_dir.name}...")
            
            try:
                output_path = converter.convert_directory(dicom_dir)
                print(f"  -> {output_path}")
            except Exception as e:
                print(f"  Error: {e}")
    else:
        # Single directory
        print("Loading DICOM series...")
        
        loader = DICOMLoader()
        volume, metadata = loader.load_series(input_dir)
        
        print(f"Volume shape: {volume.shape}")
        print(f"Patient: {metadata.get('patient_id', 'Unknown')}")
        print(f"Study: {metadata.get('study_uid', 'Unknown')}")
        
        # Convert
        output_path = converter.convert_directory(input_dir)
        print(f"\nSaved to: {output_path}")
    
    print("\n" + "=" * 60)
    print("Conversion complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
