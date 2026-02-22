"""
dicom_to_mesh.py
----------------
Converts a folder of DICOM slices into a .ply mesh using bone HU windowing
and Marching Cubes, ready for ar_manipulator.py.

Usage:
    python dicom_to_mesh.py --input <dicom_folder> --output <out.ply>
"""

import argparse
import os
import sys
import numpy as np

import pydicom
from skimage.measure import marching_cubes
import trimesh


def load_dicom_volume(folder: str):
    """Load all DICOM slices from folder, return (volume, voxel_spacing)."""
    slices = []
    for fname in sorted(os.listdir(folder)):
        fpath = os.path.join(folder, fname)
        try:
            ds = pydicom.dcmread(fpath, force=True)
            if not hasattr(ds, "pixel_array"):
                continue
            slices.append(ds)
        except Exception:
            continue

    if not slices:
        raise RuntimeError(f"No readable DICOM files found in: {folder}")

    # Sort by slice position
    def slice_pos(ds):
        if hasattr(ds, "ImagePositionPatient"):
            return float(ds.ImagePositionPatient[2])
        if hasattr(ds, "SliceLocation"):
            return float(ds.SliceLocation)
        if hasattr(ds, "InstanceNumber"):
            return int(ds.InstanceNumber)
        return 0

    slices.sort(key=slice_pos)
    print(f"  Found {len(slices)} DICOM slices.")

    # Get voxel spacing
    ref = slices[0]
    ps = getattr(ref, "PixelSpacing", [1.0, 1.0])
    row_sp, col_sp = float(ps[0]), float(ps[1])
    if len(slices) > 1:
        z0 = slice_pos(slices[0])
        z1 = slice_pos(slices[1])
        slice_thickness = abs(z1 - z0) if abs(z1 - z0) > 0 else float(
            getattr(ref, "SliceThickness", 1.0)
        )
    else:
        slice_thickness = float(getattr(ref, "SliceThickness", 1.0))

    spacing = np.array([slice_thickness, row_sp, col_sp])
    print(f"  Voxel spacing (z, y, x): {spacing}")

    # Build volume — apply RescaleSlope / RescaleIntercept → Hounsfield Units
    vol = []
    for ds in slices:
        arr = ds.pixel_array.astype(np.float32)
        slope     = float(getattr(ds, "RescaleSlope",     1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        vol.append(arr)

    volume = np.stack(vol, axis=0)   # (Z, Y, X)
    print(f"  Volume shape: {volume.shape},  HU range: [{volume.min():.0f}, {volume.max():.0f}]")
    return volume, spacing


def extract_bone_mesh(volume: np.ndarray, spacing: np.ndarray,
                      hu_threshold: float = 300.0) -> trimesh.Trimesh:
    """
    Threshold at bone HU level, run Marching Cubes, return Trimesh.
    hu_threshold=300 catches most cortical + trabecular bone.
    """
    print(f"  Running Marching Cubes (threshold={hu_threshold} HU) …")
    verts, faces, normals, _ = marching_cubes(
        volume,
        level=hu_threshold,
        spacing=tuple(spacing),
        allow_degenerate=False,
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals,
                           process=True)

    # Taubin smoothing to reduce staircase artefacts
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=10)

    print(f"  Mesh: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")
    return mesh


def main():
    parser = argparse.ArgumentParser(description="DICOM → bone mesh (.ply)")
    parser.add_argument("--input",  "-i", required=True,
                        help="Folder containing DICOM slices")
    parser.add_argument("--output", "-o", default="bone_mesh.ply",
                        help="Output .ply path (default: bone_mesh.ply)")
    parser.add_argument("--threshold", "-t", type=float, default=300.0,
                        help="HU threshold for bone (default: 300)")
    args = parser.parse_args()

    print(f"\n=== DICOM → Mesh Converter ===")
    print(f"Input  : {args.input}")
    print(f"Output : {args.output}")

    volume, spacing = load_dicom_volume(args.input)
    mesh            = extract_bone_mesh(volume, spacing, args.threshold)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    mesh.export(args.output)
    print(f"\n  Saved → {args.output}")
    print("Done.\n")


if __name__ == "__main__":
    main()
