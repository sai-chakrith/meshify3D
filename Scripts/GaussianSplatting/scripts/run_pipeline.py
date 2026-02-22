#!/usr/bin/env python
"""
Full Pipeline Runner

Runs the complete cervical spine CT to Gaussian Splatting pipeline.

Usage:
    python run_pipeline.py --input /path/to/dicom --output /path/to/output [options]
"""

import argparse
from pathlib import Path
import sys
import time
import json

import numpy as np

# Add GaussianSplatting root to path so src/ is importable
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Run complete cervical spine CT pipeline"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Input DICOM directory or NIfTI file"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output directory"
    )
    parser.add_argument(
        "--annotations",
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
        "--skip-steps",
        type=str,
        nargs="+",
        default=[],
        choices=["convert", "preprocess", "segment", "fracture", "mesh", "gsplat", "nerf", "visualize"],
        help="Steps to skip"
    )
    parser.add_argument(
        "--only-steps",
        type=str,
        nargs="+",
        default=None,
        choices=["convert", "preprocess", "segment", "fracture", "mesh", "gsplat", "nerf", "visualize"],
        help="Only run these steps"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="gsplat",
        choices=["gsplat", "nerf", "both"],
        help="3D representation method: gsplat (Gaussian Splatting), nerf (OpenNeRF/Nerfacto), or both"
    )
    parser.add_argument(
        "--nerf-method",
        type=str,
        default="nerfacto",
        choices=["nerfacto", "opennerf"],
        help="NeRF variant when --method is nerf or both"
    )
    parser.add_argument(
        "--num-gsplat-iterations",
        type=int,
        default=30000,
        help="Gaussian splatting training iterations"
    )
    parser.add_argument(
        "--num-nerf-iterations",
        type=int,
        default=30000,
        help="NeRF training iterations"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for inference and training"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine which steps to run
    all_steps = ["convert", "preprocess", "segment", "fracture", "mesh", "gsplat", "nerf", "visualize"]

    # Auto-adjust steps based on --method
    if args.method == "nerf" and args.only_steps is None:
        # Replace gsplat with nerf
        if "gsplat" not in args.skip_steps:
            args.skip_steps.append("gsplat")
    elif args.method == "gsplat" and args.only_steps is None:
        if "nerf" not in args.skip_steps:
            args.skip_steps.append("nerf")
    # method == "both" keeps both steps active
    
    if args.only_steps:
        steps = args.only_steps
    else:
        steps = [s for s in all_steps if s not in args.skip_steps]
    
    print("=" * 70)
    print("  Cervical Spine CT → Gaussian Splatting Pipeline")
    print("=" * 70)
    print(f"\nInput:  {input_path}")
    print(f"Output: {output_dir}")
    print(f"Steps:  {', '.join(steps)}")
    print(f"Device: {args.device}")
    print()
    
    start_time = time.time()
    results = {}
    
    # Create subdirectories
    nifti_dir = output_dir / "nifti"
    processed_dir = output_dir / "processed"
    seg_dir = output_dir / "segmentation"
    fracture_dir = output_dir / "fractures"
    mesh_dir = output_dir / "meshes"
    gsplat_dir = output_dir / "gsplat"
    nerf_dir = output_dir / "nerf"
    viz_dir = output_dir / "visualization"
    
    # Track file paths through pipeline
    volume_path = None
    
    try:
        # Step 1: Convert DICOM to NIfTI
        if "convert" in steps:
            print("\n" + "=" * 70)
            print("Step 1: DICOM to NIfTI Conversion")
            print("=" * 70)
            
            if input_path.suffix in ['.nii', '.gz']:
                print("Input is already NIfTI, skipping conversion")
                volume_path = input_path
            else:
                nifti_dir.mkdir(parents=True, exist_ok=True)
                
                from src.preprocessing import DICOMToNIfTIConverter
                
                converter = DICOMToNIfTIConverter()
                nifti_info = converter.convert(
                    dicom_dir=input_path,
                    output_path=nifti_dir / "volume.nii.gz"
                )
                volume_path = nifti_info.filepath
                
                print(f"Converted to: {volume_path}")
            
            results['convert'] = {'path': str(volume_path)}
        else:
            # Look for existing NIfTI
            if input_path.suffix in ['.nii', '.gz']:
                volume_path = input_path
            else:
                nifti_files = list(nifti_dir.glob("*.nii.gz"))
                if nifti_files:
                    volume_path = nifti_files[0]
        
        # Step 2: Preprocess
        if "preprocess" in steps and volume_path is not None:
            print("\n" + "=" * 70)
            print("Step 2: Volume Preprocessing")
            print("=" * 70)
            
            processed_dir.mkdir(parents=True, exist_ok=True)
            processed_path = processed_dir / "preprocessed.nii.gz"
            
            import nibabel as nib
            from src.preprocessing import HUWindowing, VolumeResampler, IntensityNormalizer
            
            print("Loading volume...")
            nii = nib.load(str(volume_path))
            volume = nii.get_fdata()
            affine = nii.affine
            spacing = tuple(abs(affine[i, i]) for i in range(3))
            
            print("Applying bone windowing...")
            windowing = HUWindowing(window="bone")
            volume = windowing.apply(volume)
            
            print("Resampling to 1mm isotropic...")
            resampler = VolumeResampler(target_spacing=(1.0, 1.0, 1.0))
            volume, _, affine = resampler.resample(volume, spacing, affine)
            
            print("Normalizing intensity...")
            normalizer = IntensityNormalizer(method="minmax")
            volume = normalizer.fit_transform(volume)
            
            print("Saving preprocessed volume...")
            nii_out = nib.Nifti1Image(volume.astype(np.float32), affine)
            nib.save(nii_out, str(processed_path))
            
            volume_path = processed_path
            results['preprocess'] = {
                'path': str(processed_path),
                'shape': list(volume.shape)
            }
            
            print(f"Output: {processed_path}")
        else:
            # Look for existing preprocessed
            processed_files = list(processed_dir.glob("*.nii.gz"))
            if processed_files:
                volume_path = processed_files[0]
        
        # Step 3: Segment vertebrae
        if "segment" in steps and volume_path is not None:
            print("\n" + "=" * 70)
            print("Step 3: Vertebrae Segmentation")
            print("=" * 70)
            
            seg_dir.mkdir(parents=True, exist_ok=True)
            
            from src.segmentation import VertebraeSegmentor
            
            print("Running TotalSegmentator...")
            segmentor = VertebraeSegmentor(device=args.device)
            seg_result = segmentor.segment(
                input_path=volume_path,
                output_dir=seg_dir
            )
            
            print(f"Segmented: {list(seg_result.vertebrae_masks.keys())}")
            
            results['segment'] = {
                'vertebrae': list(seg_result.vertebrae_masks.keys()),
                'output_dir': str(seg_dir)
            }
        
        # Step 4: Detect fractures
        if "fracture" in steps:
            print("\n" + "=" * 70)
            print("Step 4: Fracture Detection")
            print("=" * 70)
            
            fracture_dir.mkdir(parents=True, exist_ok=True)
            
            from src.fracture_detection import FractureDetector
            
            if args.annotations is not None:
                detector = FractureDetector(
                    method="annotation",
                    annotations_path=args.annotations
                )
                
                study_id = args.study_id or input_path.stem.split('_')[0]
                fracture_result = detector.detect(study_id=study_id)
                
                fractured = fracture_result.get_fractured_vertebrae()
                print(f"Fracture detected: {fracture_result.patient_probability > 0.5}")
                if fractured:
                    print(f"Affected: {fractured}")
                
                # Save results
                with open(fracture_dir / "fracture_results.json", 'w') as f:
                    json.dump(fracture_result.to_dict(), f, indent=2)
                
                results['fracture'] = {
                    'has_fracture': fracture_result.patient_probability > 0.5,
                    'affected': fractured
                }
            else:
                print("No annotations provided, skipping annotation-based detection")
                results['fracture'] = {'has_fracture': None}
        
        # Step 5: Generate meshes
        if "mesh" in steps:
            print("\n" + "=" * 70)
            print("Step 5: Mesh Generation")
            print("=" * 70)
            
            mesh_dir.mkdir(parents=True, exist_ok=True)
            
            import nibabel as nib
            from src.mesh_generation import MarchingCubesExtractor, MeshProcessor, save_mesh, merge_meshes
            
            extractor = MarchingCubesExtractor()
            processor = MeshProcessor()
            
            # Find segmentation masks
            individual_dir = seg_dir / "individual"
            if not individual_dir.exists():
                individual_dir = seg_dir
            
            meshes = {}
            
            for mask_file in individual_dir.glob("C*.nii.gz"):
                name = mask_file.stem.replace('.nii', '')
                print(f"Processing {name}...")
                
                mask_nii = nib.load(str(mask_file))
                mask = mask_nii.get_fdata() > 0
                spacing = tuple(abs(mask_nii.affine[i, i]) for i in range(3))
                
                if mask.sum() < 100:
                    continue
                
                mesh = extractor.extract(mask.astype(np.float32), spacing)
                mesh = processor.process(mesh)
                
                save_mesh(mesh, mesh_dir / f"{name}.ply")
                meshes[name] = mesh
                
                print(f"  {mesh.num_vertices} vertices, {mesh.num_faces} faces")
            
            # Merge
            if len(meshes) > 1:
                merged = merge_meshes(list(meshes.values()))
                save_mesh(merged, mesh_dir / "cervical_spine.ply")
                print(f"Combined mesh: {merged.num_vertices} vertices")
            
            results['mesh'] = {
                'vertebrae': list(meshes.keys()),
                'output_dir': str(mesh_dir)
            }
        
        # Step 6: Train Gaussian Splatting
        if "gsplat" in steps:
            print("\n" + "=" * 70)
            print("Step 6: Gaussian Splatting Training")
            print("=" * 70)
            
            gsplat_dir.mkdir(parents=True, exist_ok=True)
            
            import trimesh
            from src.gaussian_splatting import ViewGenerator, GaussianSplattingTrainer, TrainingConfig
            from src.point_cloud import PointCloudGenerator, GaussianInitializer
            
            # Load mesh
            mesh_path = mesh_dir / "cervical_spine.ply"
            if not mesh_path.exists():
                mesh_files = list(mesh_dir.glob("*.ply"))
                if mesh_files:
                    mesh_path = mesh_files[0]
            
            print(f"Loading mesh from {mesh_path}...")
            mesh = trimesh.load(str(mesh_path))
            
            center = mesh.centroid
            radius = np.linalg.norm(mesh.extents) * 0.8
            
            # Generate views
            print("Generating training views...")
            generator = ViewGenerator(num_views=100)
            cameras = generator.generate_cameras_orbit(center, radius)
            
            views_dir = gsplat_dir / "views" / "images"
            images = generator.render_views(mesh, cameras, output_dir=views_dir)
            
            generator.save_camera_data(cameras, gsplat_dir / "views" / "transforms.json", format="transforms")
            
            # Initialize Gaussians
            print("Initializing Gaussians...")
            pc_gen = PointCloudGenerator(num_points=100000)
            point_cloud = pc_gen.sample_from_mesh(mesh)
            
            initializer = GaussianInitializer()
            initial_params = initializer.initialize(point_cloud)
            initial_params.to_ply(gsplat_dir / "initial_gaussians.ply")
            
            # Train
            print(f"Training for {args.num_gsplat_iterations} iterations...")
            config = TrainingConfig(
                num_iterations=args.num_gsplat_iterations,
                device=args.device
            )
            trainer = GaussianSplattingTrainer(config, gsplat_dir)
            trainer.setup(initial_params, images, cameras)
            train_results = trainer.train()
            
            results['gsplat'] = {
                'final_loss': train_results['final_loss'],
                'num_gaussians': train_results['num_gaussians'],
                'output_dir': str(gsplat_dir)
            }
        
        # Step 6b: Train NeRF (OpenNeRF / Nerfacto via nerfstudio)
        if "nerf" in steps:
            print("\n" + "=" * 70)
            print(f"Step 6b: NeRF Training ({args.nerf_method})")
            print("=" * 70)
            
            nerf_dir.mkdir(parents=True, exist_ok=True)
            
            import trimesh
            from src.gaussian_splatting import ViewGenerator
            from src.nerf import NerfDatasetAdapter, OpenNerfTrainer, NerfTrainingConfig
            
            # Load mesh
            mesh_path = mesh_dir / "cervical_spine.ply"
            if not mesh_path.exists():
                mesh_files = list(mesh_dir.glob("*.ply"))
                if mesh_files:
                    mesh_path = mesh_files[0]
            
            print(f"Loading mesh from {mesh_path}...")
            mesh = trimesh.load(str(mesh_path))
            
            center = mesh.centroid
            radius = np.linalg.norm(mesh.extents) * 0.8
            
            # Reuse GSplat views if they exist, otherwise generate new ones
            gsplat_views = gsplat_dir / "views"
            if gsplat_views.exists() and (gsplat_views / "transforms.json").exists():
                print("Reusing views from GSplat step...")
                adapter = NerfDatasetAdapter(nerf_dir / "dataset")
                transforms_path = adapter.from_existing_transforms(
                    gsplat_views / "transforms.json",
                    gsplat_views / "images",
                )
            else:
                print("Generating training views for NeRF...")
                generator = ViewGenerator(num_views=100)
                cameras = generator.generate_cameras_orbit(center, radius)
                
                views_dir = nerf_dir / "views" / "images"
                images = generator.render_views(mesh, cameras, output_dir=views_dir)
                
                adapter = NerfDatasetAdapter(nerf_dir / "dataset")
                transforms_path = adapter.from_pipeline_cameras(cameras, images)
            
            adapter.add_train_val_split(val_ratio=0.1)
            
            # Train
            print(f"Training {args.nerf_method} for {args.num_nerf_iterations} iterations...")
            nerf_config = NerfTrainingConfig(
                method=args.nerf_method,
                max_num_iterations=args.num_nerf_iterations,
                device=args.device,
            )
            nerf_trainer = OpenNerfTrainer(nerf_config, nerf_dir / "model")
            nerf_trainer.setup_from_transforms(transforms_path)
            nerf_results = nerf_trainer.train()
            
            results['nerf'] = {
                'method': args.nerf_method,
                'final_step': nerf_results.get('final_step', 0),
                'total_time': nerf_results.get('total_time', 0),
                'output_dir': str(nerf_dir),
            }
        
        # Step 7: Visualize
        if "visualize" in steps:
            print("\n" + "=" * 70)
            print("Step 7: Visualization")
            print("=" * 70)
            
            viz_dir.mkdir(parents=True, exist_ok=True)
            
            from src.visualization import InteractiveViewer
            
            viewer = InteractiveViewer()
            
            if volume_path and volume_path.exists():
                viewer.load_volume(volume_path)
            
            combined_mesh = mesh_dir / "cervical_spine.ply"
            if combined_mesh.exists():
                viewer.load_mesh(combined_mesh)
            
            gsplat_model = gsplat_dir / "final_gaussians.ply"
            if gsplat_model.exists():
                viewer.load_gaussians(gsplat_model)
            
            # Save panel view
            viewer.create_panel_view(output_path=viz_dir / "pipeline_results.png")
            
            results['visualize'] = {'output_dir': str(viz_dir)}
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        results['error'] = str(e)
    
    # Save results
    total_time = time.time() - start_time
    results['total_time_seconds'] = total_time
    
    with open(output_dir / "pipeline_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Summary
    print("\n" + "=" * 70)
    print("  Pipeline Complete")
    print("=" * 70)
    print(f"\nTotal time: {total_time/60:.1f} minutes")
    print(f"Output: {output_dir}")
    print(f"Results: {output_dir / 'pipeline_results.json'}")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
