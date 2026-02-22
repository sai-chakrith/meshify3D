#!/usr/bin/env python
"""
Script 06: Train Gaussian Splatting

Trains 3D Gaussian Splatting model from meshes.

Usage:
    python 06_train_gaussians.py --mesh meshes/cervical_spine.ply --output gsplat/
"""

import argparse
from pathlib import Path
import sys

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Train 3D Gaussian Splatting model"
    )
    parser.add_argument(
        "--mesh", "-m",
        type=str,
        required=True,
        help="Input mesh file or directory of meshes"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output directory for Gaussian model"
    )
    parser.add_argument(
        "--num-views",
        type=int,
        default=100,
        help="Number of training views to generate"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[800, 800],
        help="Training image dimensions"
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=30000,
        help="Number of training iterations"
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=100000,
        help="Number of initial Gaussians"
    )
    parser.add_argument(
        "--sh-degree",
        type=int,
        default=3,
        help="Spherical harmonics degree"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for training"
    )
    parser.add_argument(
        "--skip-view-generation",
        action="store_true",
        help="Skip view generation (use existing views)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gsplat_training.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    mesh_path = Path(args.mesh)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Gaussian Splatting Training")
    print("=" * 60)
    print(f"Mesh:   {mesh_path}")
    print(f"Output: {output_dir}")
    print(f"Views:  {args.num_views}")
    print(f"Iterations: {args.num_iterations}")
    print()
    
    # Load mesh
    import trimesh
    
    print("Loading mesh...")
    
    if mesh_path.is_dir():
        # Load and merge multiple meshes
        meshes = []
        for mesh_file in mesh_path.glob("*.ply"):
            meshes.append(trimesh.load(str(mesh_file)))
        mesh = trimesh.util.concatenate(meshes)
    else:
        mesh = trimesh.load(str(mesh_path))
    
    print(f"Mesh: {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces")
    
    # Get mesh properties
    center = mesh.centroid
    radius = np.linalg.norm(mesh.extents) * 0.8
    
    print(f"Center: {center}")
    print(f"Radius: {radius:.2f}")
    
    # Import modules
    from src.gaussian_splatting import ViewGenerator, GaussianSplattingTrainer, TrainingConfig
    from src.point_cloud import PointCloudGenerator, GaussianInitializer
    
    # Generate training views
    views_dir = output_dir / "views"
    
    if not args.skip_view_generation:
        print("\nGenerating training views...")
        
        generator = ViewGenerator(
            image_size=tuple(args.image_size),
            num_views=args.num_views,
            camera_distance=radius
        )
        
        # Generate orbital cameras
        cameras = generator.generate_cameras_orbit(
            center=center,
            radius=radius,
            elevations=[-45, -20, 0, 20, 45, 70],
            num_azimuths=args.num_views // 6
        )
        
        print(f"  Generated {len(cameras)} cameras")
        
        # Render views
        images_dir = views_dir / "images"
        images = generator.render_views(
            mesh,
            cameras,
            output_dir=images_dir,
            return_images=True
        )
        
        print(f"  Rendered {len(images)} views")
        
        # Save camera data
        generator.save_camera_data(
            cameras,
            views_dir / "transforms.json",
            format="transforms"
        )
    else:
        print("\nLoading existing views...")
        
        import imageio
        import json
        
        images_dir = views_dir / "images"
        images = []
        for img_path in sorted(images_dir.glob("*.png")):
            images.append(imageio.imread(str(img_path)))
        
        with open(views_dir / "transforms.json") as f:
            transforms_data = json.load(f)
        
        # Reconstruct cameras
        from src.gaussian_splatting.view_generator import CameraParameters
        
        cameras = []
        for frame in transforms_data['frames']:
            transform = np.array(frame['transform_matrix'])
            position = transform[:3, 3]
            
            # Estimate target (looking toward origin)
            forward = transform[:3, 2]
            target = position - forward * radius
            
            cam = CameraParameters(
                position=position.astype(np.float32),
                target=target.astype(np.float32),
                up=np.array([0, 1, 0], dtype=np.float32),
                fov=np.degrees(transforms_data['camera_angle_x']),
                width=args.image_size[0],
                height=args.image_size[1]
            )
            cameras.append(cam)
        
        print(f"  Loaded {len(images)} views")
    
    # Generate initial point cloud
    print("\nGenerating initial point cloud...")
    
    pc_generator = PointCloudGenerator(
        sampling_method="poisson_disk",
        num_points=args.num_points
    )
    
    point_cloud = pc_generator.sample_from_mesh(mesh, with_colors=True)
    print(f"  {point_cloud.num_points:,} points")
    
    # Initialize Gaussians
    print("\nInitializing Gaussians...")
    
    initializer = GaussianInitializer(
        sh_degree=args.sh_degree,
        initial_opacity=0.8,
        scale_method="neighbor"
    )
    
    initial_params = initializer.initialize(point_cloud)
    
    print(f"  {initial_params.num_gaussians:,} Gaussians")
    print(f"  SH degree: {args.sh_degree}")
    
    # Save initial Gaussians
    initial_path = output_dir / "initial_gaussians.ply"
    initial_params.to_ply(initial_path)
    print(f"  Saved: {initial_path}")
    
    # Train Gaussian Splatting
    print("\nTraining Gaussian Splatting...")
    
    config = TrainingConfig(
        num_iterations=args.num_iterations,
        sh_degree=args.sh_degree,
        device=args.device,
        save_interval=5000,
        log_interval=100
    )
    
    trainer = GaussianSplattingTrainer(
        config=config,
        output_dir=output_dir
    )
    
    trainer.setup(initial_params, images, cameras)
    results = trainer.train()
    
    # Final output
    final_path = output_dir / "final_gaussians.ply"
    
    print("\n" + "=" * 60)
    print("Training Summary")
    print("=" * 60)
    print(f"Final loss: {results['final_loss']:.6f}")
    print(f"Final Gaussians: {results['num_gaussians']:,}")
    print(f"Training time: {results['training_time']/60:.1f} minutes")
    print(f"\nOutput: {output_dir}")
    print(f"Model: {final_path}")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
