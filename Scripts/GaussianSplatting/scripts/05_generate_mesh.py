#!/usr/bin/env python
"""
Script 05: Generate Mesh

Generates 3D meshes from segmentation masks using Marching Cubes.

Usage:
    python 05_generate_mesh.py --input segmentation/ --output meshes/
"""

import argparse
from pathlib import Path
import sys

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Generate 3D meshes from segmentation masks"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Input segmentation directory or mask file"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output directory for mesh files"
    )
    parser.add_argument(
        "--fractures",
        type=str,
        default=None,
        help="Path to fracture results JSON for color coding"
    )
    parser.add_argument(
        "--smooth",
        action="store_true",
        default=True,
        help="Apply smoothing to meshes"
    )
    parser.add_argument(
        "--smooth-iterations",
        type=int,
        default=10,
        help="Number of smoothing iterations"
    )
    parser.add_argument(
        "--decimate",
        action="store_true",
        default=True,
        help="Apply mesh decimation"
    )
    parser.add_argument(
        "--decimate-ratio",
        type=float,
        default=0.5,
        help="Decimation ratio (0.5 = 50% of faces)"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="ply",
        choices=["ply", "obj", "stl", "glb"],
        help="Output mesh format"
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge all vertebrae into single mesh"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mesh_generation.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Mesh Generation")
    print("=" * 60)
    print(f"Input:  {input_path}")
    print(f"Output: {output_dir}")
    print()
    
    # Import mesh modules
    from src.mesh_generation import (
        MarchingCubesExtractor,
        MeshProcessor,
        save_mesh,
        merge_meshes,
        color_mesh_by_fracture
    )
    
    import nibabel as nib
    
    # Find mask files
    if input_path.is_file():
        mask_files = [input_path]
    else:
        # Look for individual masks
        individual_dir = input_path / "individual"
        if individual_dir.exists():
            mask_files = list(individual_dir.glob("C*.nii.gz"))
        else:
            mask_files = list(input_path.glob("C*.nii.gz"))
    
    print(f"Found {len(mask_files)} mask files")
    
    # Load fracture data if provided
    fracture_probs = {}
    if args.fractures is not None:
        import json
        with open(args.fractures) as f:
            fracture_data = json.load(f)
        
        # Extract probabilities
        for method, data in fracture_data.items():
            for vertebra, conf in data.get('vertebra_confidences', {}).items():
                fracture_probs[vertebra] = max(
                    fracture_probs.get(vertebra, 0), conf
                )
        
        print(f"Loaded fracture data: {fracture_probs}")
    
    # Initialize processors
    extractor = MarchingCubesExtractor(
        method="lewiner",
        level=0.5,
        smooth_input=True
    )
    
    processor = MeshProcessor(
        smooth_iterations=args.smooth_iterations if args.smooth else 0,
        decimate_ratio=args.decimate_ratio if args.decimate else 1.0
    )
    
    # Process each mask
    meshes = {}
    
    for mask_file in mask_files:
        name = mask_file.stem.replace('.nii', '')
        print(f"\nProcessing {name}...")
        
        # Load mask
        mask_nii = nib.load(str(mask_file))
        mask = mask_nii.get_fdata() > 0
        affine = mask_nii.affine
        
        # Get spacing
        spacing = tuple(abs(affine[i, i]) for i in range(3))
        
        print(f"  Shape: {mask.shape}, Spacing: {spacing}")
        print(f"  Voxels: {mask.sum():,}")
        
        if mask.sum() < 100:
            print(f"  Warning: Too few voxels, skipping")
            continue
        
        # Extract surface
        mesh = extractor.extract(mask.astype(np.float32), spacing=spacing)
        print(f"  Extracted: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces")
        
        if mesh.num_vertices == 0:
            print(f"  Warning: Empty mesh, skipping")
            continue
        
        # Process mesh
        mesh = processor.process(mesh, smooth=args.smooth, decimate=args.decimate)
        print(f"  Processed: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces")
        
        # Color by fracture probability
        if name in fracture_probs:
            prob = fracture_probs[name]
            print(f"  Fracture probability: {prob:.2f}")
            
            # Create probability map for vertices
            vertex_probs = np.full(mesh.num_vertices, prob)
            mesh = color_mesh_by_fracture(mesh, vertex_probs)
        
        # Save mesh
        mesh_path = output_dir / f"{name}.{args.format}"
        save_mesh(mesh, mesh_path, file_format=args.format)
        print(f"  Saved: {mesh_path}")
        
        meshes[name] = mesh
    
    # Merge meshes if requested
    if args.merge and len(meshes) > 1:
        print("\nMerging meshes...")
        
        mesh_list = list(meshes.values())
        labels = list(range(1, len(mesh_list) + 1))
        
        merged = merge_meshes(mesh_list, labels)
        
        merged_path = output_dir / f"cervical_spine.{args.format}"
        save_mesh(merged, merged_path, file_format=args.format)
        
        print(f"Merged mesh: {merged.num_vertices:,} vertices, {merged.num_faces:,} faces")
        print(f"Saved: {merged_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("Mesh Generation Summary")
    print("=" * 60)
    
    total_vertices = 0
    total_faces = 0
    
    for name, mesh in meshes.items():
        total_vertices += mesh.num_vertices
        total_faces += mesh.num_faces
        fracture = f" (fracture: {fracture_probs.get(name, 0):.2f})" if name in fracture_probs else ""
        print(f"  {name}: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces{fracture}")
    
    print(f"\nTotal: {total_vertices:,} vertices, {total_faces:,} faces")
    print(f"Output: {output_dir}")
    
    print("\n" + "=" * 60)
    print("Mesh generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
