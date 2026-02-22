#!/usr/bin/env python
"""
Script 06b: Train OpenNeRF / Nerfacto

Alternative to 06_train_gaussians.py — trains a Neural Radiance Field
via nerfstudio instead of (or alongside) Gaussian Splatting.

Usage:
    python 06b_train_nerf.py --mesh meshes/cervical_spine.ply --output nerf/
    python 06b_train_nerf.py --mesh meshes/ --output nerf/ --method opennerf
    python 06b_train_nerf.py --views gsplat/views/ --output nerf/ --skip-view-generation
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

# Add GaussianSplatting root to path so src/ is importable
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Train OpenNeRF / Nerfacto model from cervical spine meshes"
    )

    # ---- Input / Output ------------------------------------------------
    parser.add_argument(
        "--mesh", "-m",
        type=str,
        default=None,
        help="Input mesh file or directory of meshes (PLY/OBJ)",
    )
    parser.add_argument(
        "--views",
        type=str,
        default=None,
        help="Existing views directory (with transforms.json + images/)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output directory for NeRF model",
    )

    # ---- Method --------------------------------------------------------
    parser.add_argument(
        "--method",
        type=str,
        default="nerfacto",
        choices=["nerfacto", "opennerf"],
        help="NeRF method to train (default: nerfacto)",
    )

    # ---- View generation -----------------------------------------------
    parser.add_argument(
        "--num-views",
        type=int,
        default=100,
        help="Number of training views to generate",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[800, 800],
        help="Training image dimensions (width height)",
    )
    parser.add_argument(
        "--skip-view-generation",
        action="store_true",
        help="Skip view generation; use existing views from --views",
    )

    # ---- Training ------------------------------------------------------
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=30000,
        help="Number of training iterations",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for training",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Enable nerfstudio web viewer during training",
    )

    # ---- Export ---------------------------------------------------------
    parser.add_argument(
        "--export-pointcloud",
        action="store_true",
        help="Export point cloud after training",
    )
    parser.add_argument(
        "--export-mesh",
        action="store_true",
        help="Export mesh via marching cubes after training",
    )
    parser.add_argument(
        "--export-num-points",
        type=int,
        default=1_000_000,
        help="Number of points for point cloud export",
    )
    parser.add_argument(
        "--export-mesh-resolution",
        type=int,
        default=256,
        help="Grid resolution for mesh export",
    )

    # ---- Config --------------------------------------------------------
    parser.add_argument(
        "--config",
        type=str,
        default="configs/nerf_training.yaml",
        help="Path to YAML configuration file",
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"  NeRF Training — {args.method}")
    print("=" * 60)
    print(f"  Output:     {output_dir}")
    print(f"  Iterations: {args.num_iterations}")
    print(f"  Device:     {args.device}")
    print()

    # ==================================================================
    # Step 1: Resolve training views
    # ==================================================================
    views_dir = None
    transforms_path = None

    if args.skip_view_generation and args.views:
        # Use pre-existing views
        views_dir = Path(args.views)
        transforms_path = views_dir / "transforms.json"

        if not transforms_path.exists():
            # nerfstudio-adapter format: transforms.json is in parent
            transforms_path = views_dir.parent / "transforms.json"

        if not transforms_path.exists():
            print(f"ERROR: transforms.json not found in {views_dir} or its parent")
            sys.exit(1)

        print(f"Using existing views from {views_dir}")
        n_images = len(list((views_dir / "images").glob("*.png"))) if (views_dir / "images").exists() else 0
        if n_images == 0:
            n_images = len(list(views_dir.glob("*.png")))
        print(f"  Found {n_images} images")

    elif args.mesh:
        # Generate views from mesh
        mesh_path = Path(args.mesh)
        print(f"Loading mesh from {mesh_path}...")

        import trimesh

        if mesh_path.is_dir():
            meshes = []
            for mesh_file in sorted(mesh_path.glob("*.ply")):
                meshes.append(trimesh.load(str(mesh_file)))
                print(f"  Loaded {mesh_file.name}")
            if not meshes:
                print(f"ERROR: No PLY files found in {mesh_path}")
                sys.exit(1)
            mesh = trimesh.util.concatenate(meshes)
        else:
            mesh = trimesh.load(str(mesh_path))

        print(f"  Vertices: {len(mesh.vertices):,}")
        print(f"  Faces:    {len(mesh.faces):,}")

        center = mesh.centroid
        radius = np.linalg.norm(mesh.extents) * 0.8
        print(f"  Center:   {center}")
        print(f"  Radius:   {radius:.2f}")

        # Generate synthetic views
        print(f"\nGenerating {args.num_views} training views...")

        from src.gaussian_splatting import ViewGenerator

        generator = ViewGenerator(
            image_size=tuple(args.image_size),
            num_views=args.num_views,
            camera_distance=radius,
        )

        cameras = generator.generate_cameras_orbit(
            center=center,
            radius=radius,
            elevations=[-45, -20, 0, 20, 45, 70],
            num_azimuths=max(1, args.num_views // 6),
        )
        print(f"  Generated {len(cameras)} cameras")

        images_dir = output_dir / "views" / "images"
        images = generator.render_views(
            mesh, cameras, output_dir=images_dir, return_images=True
        )
        print(f"  Rendered {len(images)} views")

        # Save GSplat-style transforms (for reference)
        generator.save_camera_data(
            cameras,
            output_dir / "views" / "transforms_gsplat.json",
            format="transforms",
        )

        # Convert to nerfstudio format
        print("  Converting to nerfstudio dataset format...")
        from src.nerf import NerfDatasetAdapter

        adapter = NerfDatasetAdapter(output_dir / "dataset")
        transforms_path = adapter.from_pipeline_cameras(cameras, images)
        adapter.add_train_val_split(val_ratio=0.1)

        views_dir = output_dir / "dataset"
        print(f"  Dataset → {views_dir}")

    else:
        print("ERROR: Either --mesh or (--views + --skip-view-generation) is required")
        sys.exit(1)

    # ==================================================================
    # Step 2: Prepare nerfstudio dataset (if using existing views)
    # ==================================================================
    if args.skip_view_generation and views_dir:
        # Check if already in nerfstudio format
        ns_transforms = views_dir / "transforms.json"
        if ns_transforms.exists():
            with open(ns_transforms) as f:
                tdata = json.load(f)
            # nerfstudio format has per-frame fl_x or global camera_model
            if "camera_model" in tdata or (
                tdata.get("frames") and "fl_x" in tdata["frames"][0]
            ):
                print("  Dataset already in nerfstudio format ✓")
                transforms_path = ns_transforms
            else:
                # Convert from GSplat format
                print("  Converting GSplat transforms → nerfstudio format...")
                from src.nerf import NerfDatasetAdapter

                images_subdir = views_dir / "images"
                if not images_subdir.exists():
                    images_subdir = views_dir

                adapter = NerfDatasetAdapter(output_dir / "dataset")
                transforms_path = adapter.from_existing_transforms(
                    ns_transforms,
                    images_subdir,
                    image_width=args.image_size[0],
                    image_height=args.image_size[1],
                )
                adapter.add_train_val_split(val_ratio=0.1)
                views_dir = output_dir / "dataset"
                print(f"  Converted → {views_dir}")

    # ==================================================================
    # Step 3: Train NeRF
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  Training {args.method} for {args.num_iterations} iterations")
    print(f"{'=' * 60}\n")

    from src.nerf import OpenNerfTrainer, NerfTrainingConfig

    config = NerfTrainingConfig(
        method=args.method,
        max_num_iterations=args.num_iterations,
        device=args.device,
        viewer_enabled=args.viewer,
        steps_per_save=5000,
        steps_per_eval_image=500,
        steps_per_eval_batch=500,
    )

    trainer = OpenNerfTrainer(config=config, output_dir=output_dir / "model")
    trainer.setup_from_transforms(
        transforms_path=transforms_path,
        experiment_name="cervical_spine_nerf",
    )

    results = trainer.train()

    # ==================================================================
    # Step 4: Optional exports
    # ==================================================================
    if args.export_pointcloud:
        print(f"\n{'=' * 60}")
        print("  Exporting Point Cloud")
        print(f"{'=' * 60}")
        try:
            pc_path = trainer.export_pointcloud(
                output_path=output_dir / "exports" / "pointcloud.ply",
                num_points=args.export_num_points,
            )
            print(f"  Point cloud → {pc_path}")
        except Exception as exc:
            print(f"  Point cloud export failed: {exc}")

    if args.export_mesh:
        print(f"\n{'=' * 60}")
        print("  Exporting Mesh")
        print(f"{'=' * 60}")
        try:
            mesh_path = trainer.export_mesh(
                output_path=output_dir / "exports" / "nerf_mesh.ply",
                resolution=args.export_mesh_resolution,
            )
            print(f"  Mesh → {mesh_path}")
        except Exception as exc:
            print(f"  Mesh export failed: {exc}")

    # ==================================================================
    # Summary
    # ==================================================================
    print(f"\n{'=' * 60}")
    print("  Training Summary")
    print(f"{'=' * 60}")
    print(f"  Method:       {results.get('method', args.method)}")
    print(f"  Final step:   {results.get('final_step', '?')}")
    print(f"  Time:         {results.get('total_time', 0)/60:.1f} minutes")
    print(f"  Output:       {output_dir}")
    if results.get("checkpoint_dir"):
        print(f"  Checkpoint:   {results['checkpoint_dir']}")
    print(f"\n{'=' * 60}")
    print("  Training complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
