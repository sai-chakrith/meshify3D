#!/usr/bin/env python
"""
Script 07: Visualize Results

Visualizes pipeline results including volumes, meshes, and Gaussian Splatting.

Usage:
    python 07_visualize_results.py --volume processed.nii.gz --mesh meshes/ --gaussians gsplat/
"""

import argparse
from pathlib import Path
import sys

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Visualize cervical spine pipeline results"
    )
    parser.add_argument(
        "--volume", "-v",
        type=str,
        default=None,
        help="CT volume file (NIfTI)"
    )
    parser.add_argument(
        "--segmentation", "-s",
        type=str,
        default=None,
        help="Segmentation masks directory"
    )
    parser.add_argument(
        "--mesh", "-m",
        type=str,
        default=None,
        help="Mesh file or directory"
    )
    parser.add_argument(
        "--gaussians", "-g",
        type=str,
        default=None,
        help="Gaussian splatting model path"
    )
    parser.add_argument(
        "--fractures", "-f",
        type=str,
        default=None,
        help="Fracture detection results JSON"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory for rendered images/videos"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="interactive",
        choices=["interactive", "render", "comparison", "video"],
        help="Visualization mode"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[1024, 768],
        help="Output image dimensions"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Pipeline Visualization")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    print()
    
    # Create output directory
    if args.output is not None:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = None
    
    # Import visualization modules
    from src.visualization import (
        VolumeViewer,
        MeshViewer,
        SplatViewer,
        InteractiveViewer
    )
    
    # Load fracture data if provided
    fracture_probs = {}
    if args.fractures is not None:
        import json
        with open(args.fractures) as f:
            fracture_data = json.load(f)
        
        for method, data in fracture_data.items():
            for vertebra, conf in data.get('vertebra_confidences', {}).items():
                fracture_probs[vertebra] = max(
                    fracture_probs.get(vertebra, 0), conf
                )
        
        print(f"Loaded fracture data: {fracture_probs}")
    
    if args.mode == "interactive":
        # Interactive mode with all data
        viewer = InteractiveViewer(window_size=tuple(args.image_size))
        
        if args.volume is not None:
            print(f"Loading volume: {args.volume}")
            viewer.load_volume(args.volume)
        
        if args.mesh is not None:
            mesh_path = Path(args.mesh)
            if mesh_path.is_dir():
                for mesh_file in mesh_path.glob("*.ply"):
                    name = mesh_file.stem
                    print(f"Loading mesh: {name}")
                    viewer.load_mesh(mesh_file, name=name)
            else:
                print(f"Loading mesh: {mesh_path}")
                viewer.load_mesh(mesh_path)
        
        if args.gaussians is not None:
            print(f"Loading Gaussians: {args.gaussians}")
            viewer.load_gaussians(args.gaussians)
        
        # Show panel view
        viewer.create_panel_view(
            output_path=output_dir / "panel_view.png" if output_dir else None
        )
        
    elif args.mode == "render":
        # Render static views
        if args.volume is not None:
            import nibabel as nib
            
            print("Rendering volume slices...")
            nii = nib.load(args.volume)
            volume = nii.get_fdata()
            spacing = tuple(abs(nii.affine[i, i]) for i in range(3))
            
            viewer = VolumeViewer(volume, spacing)
            
            # Multi-slice view
            fig = viewer.show_multi_slice(num_slices=9, axis=0)
            if output_dir:
                fig.savefig(output_dir / "volume_slices.png", dpi=150)
            
            import matplotlib.pyplot as plt
            plt.show()
        
        if args.mesh is not None:
            print("Rendering meshes...")
            
            mesh_viewer = MeshViewer()
            mesh_path = Path(args.mesh)
            
            import trimesh
            
            if mesh_path.is_dir():
                for mesh_file in mesh_path.glob("*.ply"):
                    name = mesh_file.stem
                    mesh = trimesh.load(str(mesh_file))
                    
                    # Color by fracture
                    color = None
                    if name in fracture_probs:
                        prob = fracture_probs[name]
                        if prob > 0.7:
                            color = (1.0, 0.2, 0.2)
                        elif prob > 0.3:
                            color = (1.0, 0.6, 0.2)
                    
                    mesh_viewer.add_mesh(name, mesh, color=color)
            else:
                mesh = trimesh.load(str(mesh_path))
                mesh_viewer.add_mesh('spine', mesh)
            
            mesh_viewer.render_multi_view(
                output_dir or Path("./renders"),
                views=['iso', 'xy', 'xz', 'yz'],
                image_size=tuple(args.image_size)
            )
            
            mesh_viewer.show()
        
        if args.gaussians is not None:
            print("Rendering Gaussians...")
            
            splat_viewer = SplatViewer()
            splat_viewer.load_model(args.gaussians)
            
            splat_viewer.show_rendered_view(image_size=tuple(args.image_size))
        
    elif args.mode == "comparison":
        # Side-by-side comparison
        if args.mesh is None or args.gaussians is None:
            print("Error: Both --mesh and --gaussians required for comparison mode")
            return
        
        from src.visualization import create_comparison_view
        
        mesh_path = Path(args.mesh)
        if mesh_path.is_dir():
            # Find combined mesh
            combined = list(mesh_path.glob("*spine*.ply"))
            if combined:
                mesh_path = combined[0]
            else:
                mesh_path = list(mesh_path.glob("*.ply"))[0]
        
        create_comparison_view(
            args.gaussians,
            str(mesh_path),
            output_path=output_dir / "comparison.png" if output_dir else None
        )
        
    elif args.mode == "video":
        # Render video
        if args.gaussians is not None:
            print("Rendering Gaussian orbit video...")
            
            splat_viewer = SplatViewer()
            splat_viewer.load_model(args.gaussians)
            
            video_path = output_dir / "gaussian_orbit.mp4" if output_dir else Path("./gaussian_orbit.mp4")
            
            splat_viewer.render_orbit_animation(
                video_path,
                num_frames=120,
                fps=30,
                image_size=tuple(args.image_size)
            )
            
            print(f"Video saved to {video_path}")
        
        if args.mesh is not None:
            print("Rendering mesh rotation video...")
            
            import trimesh
            
            mesh_path = Path(args.mesh)
            if mesh_path.is_dir():
                meshes = []
                for mesh_file in mesh_path.glob("*.ply"):
                    meshes.append(trimesh.load(str(mesh_file)))
                mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
            else:
                mesh = trimesh.load(str(mesh_path))
            
            mesh_viewer = MeshViewer()
            mesh_viewer.add_mesh('spine', mesh)
            
            video_path = output_dir / "mesh_rotation.gif" if output_dir else Path("./mesh_rotation.gif")
            mesh_viewer.create_animation(video_path, num_frames=120, fps=30)
    
    print("\n" + "=" * 60)
    print("Visualization complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
