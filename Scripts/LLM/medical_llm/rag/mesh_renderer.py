"""
Mesh Snapshot Renderer

Renders 3D meshes and CT volume slices as 2D images 
that can be sent to a Vision Language Model for analysis.

This module bridges the 3D pipeline outputs with the 2D image
inputs that VLMs require.
"""

import io
import base64
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


class MeshSnapshotRenderer:
    """
    Renders multi-view snapshots of meshes for VLM consumption.

    Generates standardized views:
    - Anterior (front)
    - Lateral (side)
    - Superior (top)
    - Isometric (3/4 view)
    """

    # Standard medical viewing angles (azimuth, elevation) in degrees
    STANDARD_VIEWS = {
        "anterior": (0, 0),
        "posterior": (180, 0),
        "lateral_right": (90, 0),
        "lateral_left": (-90, 0),
        "superior": (0, 90),
        "isometric": (45, 30),
    }

    def __init__(
        self,
        image_size: Tuple[int, int] = (512, 512),
        background_color: str = "white",
    ):
        self.image_size = image_size
        self.background_color = background_color

    def render_mesh_views(
        self,
        mesh_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        views: Optional[List[str]] = None,
    ) -> List[Path]:
        """
        Render multiple views of a mesh file.

        Args:
            mesh_path: Path to PLY/OBJ mesh file.
            output_dir: Where to save rendered PNGs. If None, uses temp dir.
            views: List of view names from STANDARD_VIEWS. Default: all views.

        Returns:
            List of paths to rendered PNG images.
        """
        import trimesh

        if views is None:
            views = ["anterior", "lateral_right", "superior", "isometric"]

        mesh_path = Path(mesh_path)
        mesh = trimesh.load(str(mesh_path))

        if output_dir is None:
            import tempfile
            output_dir = Path(tempfile.mkdtemp(prefix="mesh_views_"))
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        rendered_paths = []

        for view_name in views:
            if view_name not in self.STANDARD_VIEWS:
                continue

            azim, elev = self.STANDARD_VIEWS[view_name]
            output_path = output_dir / f"{mesh_path.stem}_{view_name}.png"

            try:
                self._render_single_view(mesh, azim, elev, output_path)
                rendered_paths.append(output_path)
            except Exception as e:
                print(f"Warning: Failed to render {view_name} view: {e}")

        return rendered_paths

    def render_mesh_to_base64(
        self,
        mesh_path: Union[str, Path],
        views: Optional[List[str]] = None,
    ) -> List[dict]:
        """
        Render mesh views and return as base64-encoded images.
        Suitable for passing directly to VLM APIs or Azure Functions.

        Returns:
            List of dicts with 'data' (base64 str), 'mime_type', 'view_name'.
        """
        import trimesh

        if views is None:
            views = ["anterior", "lateral_right", "isometric"]

        mesh = trimesh.load(str(mesh_path))
        results = []

        for view_name in views:
            if view_name not in self.STANDARD_VIEWS:
                continue

            azim, elev = self.STANDARD_VIEWS[view_name]

            try:
                img_bytes = self._render_to_bytes(mesh, azim, elev)
                results.append({
                    "data": base64.b64encode(img_bytes).decode("utf-8"),
                    "mime_type": "image/png",
                    "view_name": view_name,
                })
            except Exception as e:
                print(f"Warning: Failed to render {view_name}: {e}")

        return results

    def render_ct_slices(
        self,
        volume_path: Union[str, Path],
        num_slices: int = 3,
        axis: int = 0,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> List[Path]:
        """
        Render representative CT slices as images.

        Args:
            volume_path: Path to NIfTI volume.
            num_slices: Number of evenly-spaced slices to render.
            axis: Slice axis (0=axial, 1=coronal, 2=sagittal).
            output_dir: Where to save images.

        Returns:
            List of paths to rendered slice images.
        """
        import nibabel as nib
        import matplotlib

        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt

        nii = nib.load(str(volume_path))
        volume = nii.get_fdata()

        if output_dir is None:
            import tempfile
            output_dir = Path(tempfile.mkdtemp(prefix="ct_slices_"))
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        # Pick evenly spaced slices
        total = volume.shape[axis]
        indices = np.linspace(total * 0.2, total * 0.8, num_slices, dtype=int)

        axis_names = {0: "axial", 1: "coronal", 2: "sagittal"}
        axis_name = axis_names.get(axis, f"axis{axis}")

        rendered_paths = []

        for idx in indices:
            if axis == 0:
                slice_data = volume[idx, :, :]
            elif axis == 1:
                slice_data = volume[:, idx, :]
            else:
                slice_data = volume[:, :, idx]

            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            ax.imshow(slice_data.T, cmap="bone", origin="lower")
            ax.set_title(f"{axis_name.capitalize()} Slice {idx}")
            ax.axis("off")

            output_path = output_dir / f"{axis_name}_slice_{idx:04d}.png"
            fig.savefig(output_path, dpi=100, bbox_inches="tight", facecolor="black")
            plt.close(fig)

            rendered_paths.append(output_path)

        return rendered_paths

    def render_ct_slices_to_base64(
        self,
        volume_path: Union[str, Path],
        num_slices: int = 3,
        axis: int = 0,
    ) -> List[dict]:
        """Render CT slices and return as base64."""
        paths = self.render_ct_slices(volume_path, num_slices, axis)
        results = []
        for p in paths:
            with open(p, "rb") as f:
                data = base64.b64encode(f.read()).decode("utf-8")
            results.append({
                "data": data,
                "mime_type": "image/png",
                "view_name": p.stem,
            })
        return results

    def _render_single_view(
        self,
        mesh,
        azimuth: float,
        elevation: float,
        output_path: Path,
    ) -> None:
        """Render a single view of a mesh using matplotlib 3D."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")

        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)

        # Create polygon collection
        poly = Poly3DCollection(
            vertices[faces],
            alpha=0.7,
            edgecolor="gray",
            linewidth=0.1,
        )

        # Color by vertex height (Z-axis) for anatomical context
        face_centers = vertices[faces].mean(axis=1)
        z_vals = face_centers[:, 2]
        z_norm = (z_vals - z_vals.min()) / (
            (z_vals.max() - z_vals.min()) + 1e-10
        )

        # Medical-style colormap: blue (inferior) → red (superior)
        import matplotlib.cm as cm

        colors = cm.coolwarm(z_norm)
        poly.set_facecolor(colors)

        ax.add_collection3d(poly)

        # Set view angle
        ax.view_init(elev=elevation, azim=azimuth)

        # Auto-scale
        scale = (vertices.max(axis=0) - vertices.min(axis=0)).max() / 2
        center = vertices.mean(axis=0)
        ax.set_xlim(center[0] - scale, center[0] + scale)
        ax.set_ylim(center[1] - scale, center[1] + scale)
        ax.set_zlim(center[2] - scale, center[2] + scale)
        ax.set_box_aspect([1, 1, 1])
        ax.axis("off")

        fig.savefig(
            output_path, dpi=150, bbox_inches="tight",
            facecolor="white", transparent=False,
        )
        plt.close(fig)

    def _render_to_bytes(
        self, mesh, azimuth: float, elevation: float
    ) -> bytes:
        """Render view to PNG bytes in memory."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")

        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)

        poly = Poly3DCollection(
            vertices[faces], alpha=0.7, edgecolor="gray", linewidth=0.1,
        )

        face_centers = vertices[faces].mean(axis=1)
        z_vals = face_centers[:, 2]
        z_norm = (z_vals - z_vals.min()) / (
            (z_vals.max() - z_vals.min()) + 1e-10
        )
        import matplotlib.cm as cm

        poly.set_facecolor(cm.coolwarm(z_norm))
        ax.add_collection3d(poly)

        ax.view_init(elev=elevation, azim=azimuth)

        scale = (vertices.max(axis=0) - vertices.min(axis=0)).max() / 2
        center = vertices.mean(axis=0)
        ax.set_xlim(center[0] - scale, center[0] + scale)
        ax.set_ylim(center[1] - scale, center[1] + scale)
        ax.set_zlim(center[2] - scale, center[2] + scale)
        ax.set_box_aspect([1, 1, 1])
        ax.axis("off")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return buf.read()
