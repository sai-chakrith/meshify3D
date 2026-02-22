"""
renderer_3d.py
--------------
Offscreen 3D renderer for AR manipulation.

Primary backend  : pyrender (OpenGL offscreen, RGBA output)
Fallback backend : OpenCV projection wireframe (no GPU required)

The renderer exposes a simple transform state:
  _rot_matrix  – accumulated 4×4 rotation
  scale        – uniform scale factor
  translation  – (tx, ty, tz) world-space offset

Call apply_gestures(GestureResult) each frame, then render(w, h) to
get an RGBA numpy array ready for alpha-compositing over the camera feed.
"""

import os
from typing import Optional

import cv2
import numpy as np
import trimesh

# Try to import pyrender; fall back gracefully if unavailable
try:
    import pyrender
    _PYRENDER_AVAILABLE = True
except ImportError:
    _PYRENDER_AVAILABLE = False
    print("[Renderer] pyrender not found — using wireframe fallback.")


# ──────────────────────────────────────────────────────────────────────────────

class Renderer3D:
    """
    Loads a 3D mesh and renders it offscreen, returning an RGBA image that
    can be alpha-composited over a camera frame.

    Supported formats (via trimesh): .obj, .ply, .stl, .glb, .gltf, .off
    """

    # Camera sits this far along +Z and looks toward the origin
    CAM_Z_DIST = 3.0

    def __init__(self, model_path: Optional[str] = None):
        # ── transform state ──────────────────────────────────────────────────
        self._rot_matrix = np.eye(4, dtype=np.float64)
        self.scale       = 1.0
        self.translation = np.zeros(3, dtype=np.float64)

        # ── load mesh ────────────────────────────────────────────────────────
        self._trimesh = self._load_mesh(model_path)

        # ── setup rendering backend ──────────────────────────────────────────
        self._pyrender_ok = False
        self._scene       = None
        self._mesh_node   = None
        self._offscreen   = None          # pyrender.OffscreenRenderer
        self._last_wh     = (0, 0)

        if _PYRENDER_AVAILABLE:
            self._setup_pyrender_scene()

    # ── public API ────────────────────────────────────────────────────────────

    def apply_gestures(self, gesture) -> None:
        """Update transform state from a GestureResult."""
        from gesture_detector import GestureMode

        if gesture.mode == GestureMode.ROTATE:
            dx, dy = gesture.rotation_delta
            self._apply_incremental_rotation(dx * 0.005, dy * 0.005)

        elif gesture.mode == GestureMode.SCALE:
            self.scale = float(np.clip(self.scale + gesture.scale_delta, 0.05, 8.0))

        elif gesture.mode == GestureMode.TRANSLATE:
            dx, dy = gesture.translation_delta
            self.translation[0] += dx * 0.003
            self.translation[1] -= dy * 0.003   # flip Y (screen vs world)

    def render(self, width: int, height: int) -> Optional[np.ndarray]:
        """
        Render the model at the current transform.

        Returns
        -------
        numpy.ndarray  shape (H, W, 4) uint8 RGBA  – or None if unavailable.
        """
        if not self._pyrender_ok:
            return None

        try:
            # Recreate offscreen renderer if resolution changed
            if (width, height) != self._last_wh:
                if self._offscreen is not None:
                    self._offscreen.delete()
                self._offscreen = pyrender.OffscreenRenderer(width, height)
                self._last_wh   = (width, height)
                # Fix camera aspect ratio
                for node in self._scene.camera_nodes:
                    node.camera.aspectRatio = width / height

            # Push new transform to the mesh node
            self._scene.set_pose(self._mesh_node, self._build_transform())

            color, _depth = self._offscreen.render(
                self._scene,
                flags=pyrender.RenderFlags.RGBA,
            )
            return color   # (H, W, 4) uint8

        except Exception as exc:
            print(f"[Renderer] pyrender render error: {exc}")
            return None

    def render_wireframe(self, width: int, height: int,
                         frame: np.ndarray) -> np.ndarray:
        """
        CPU-only fallback: project edges onto the camera frame with OpenCV.
        Returns a new BGR frame with the wireframe drawn on it.
        """
        out   = frame.copy()
        verts = self._trimesh.vertices.copy()          # (N, 3)

        R = self._rot_matrix[:3, :3] * self.scale
        verts = (R @ verts.T).T + self.translation

        f  = width * 0.85
        cx, cy = width / 2.0, height / 2.0

        def project(v):
            z = v[2] + self.CAM_Z_DIST
            if z < 0.01:
                return None
            return (int(f * v[0] / z + cx), int(-f * v[1] / z + cy))

        pts = [project(v) for v in verts]

        # Draw unique edges (capped so we don't bog down on dense meshes)
        edges = self._trimesh.edges_unique
        limit = min(len(edges), 4000)
        for i0, i1 in edges[:limit]:
            p0, p1 = pts[i0], pts[i1]
            if p0 and p1:
                cv2.line(out, p0, p1, (0, 210, 255), 1, cv2.LINE_AA)

        return out

    def reset(self) -> None:
        """Reset all transforms to initial state."""
        self._rot_matrix = np.eye(4, dtype=np.float64)
        self.scale       = 1.0
        self.translation = np.zeros(3, dtype=np.float64)

    # ── internal helpers ──────────────────────────────────────────────────────

    def _load_mesh(self, model_path: Optional[str]) -> trimesh.Trimesh:
        """Load a mesh from disk or create a default icosphere."""
        if model_path and os.path.exists(model_path):
            try:
                # process=False keeps vertices unmerged → sharp edges / flat shading
                loaded = trimesh.load(model_path, force="mesh", process=False)
                if isinstance(loaded, trimesh.Scene):
                    loaded = trimesh.util.concatenate(
                        [g for g in loaded.geometry.values()]
                    )
                print(f"[Renderer] Loaded: {model_path}  "
                      f"({len(loaded.vertices)} verts, {len(loaded.faces)} faces)")
            except Exception as exc:
                print(f"[Renderer] Could not load '{model_path}': {exc}")
                loaded = self._make_default_mesh()
        else:
            if model_path:
                print(f"[Renderer] File not found: {model_path} – using default")
            loaded = self._make_default_mesh()

        # Normalize: centre at origin, longest extent = 2 units
        loaded.vertices -= loaded.centroid
        extent = loaded.extents.max()
        if extent > 0:
            loaded.vertices *= (2.0 / extent)

        return loaded

    @staticmethod
    def _make_default_mesh() -> trimesh.Trimesh:
        """Icosphere – visually interesting with lots of faces to show rotation."""
        print("[Renderer] Using default icosphere mesh.")
        return trimesh.creation.icosphere(subdivisions=3, radius=1.0)

    def _setup_pyrender_scene(self) -> None:
        """Create a pyrender Scene with mesh, camera, and lights."""
        try:
            self._scene = pyrender.Scene(
                ambient_light=np.array([0.08, 0.08, 0.08, 1.0]),  # low ambient = stronger shadows
                bg_color=np.array([0.0, 0.0, 0.0, 0.0]),
            )

            # Material – bone white, matte (no metallic sheen that hides detail)
            material = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=[0.92, 0.88, 0.78, 1.0],  # warm bone white
                metallicFactor=0.0,
                roughnessFactor=0.85,
            )
            # smooth=False → flat shading per-face, reveals all surface detail
            pr_mesh = pyrender.Mesh.from_trimesh(
                self._trimesh, material=material, smooth=False
            )
            self._mesh_node = self._scene.add(pr_mesh, pose=np.eye(4))

            # Perspective camera
            camera    = pyrender.PerspectiveCamera(yfov=np.pi / 3.0, aspectRatio=16/9)
            cam_pose  = np.eye(4)
            cam_pose[2, 3] = self.CAM_Z_DIST
            self._scene.add(camera, pose=cam_pose)

            # Key light (warm white, high intensity from upper-front)
            key_light      = pyrender.DirectionalLight(color=np.array([1.0, 0.97, 0.92]), intensity=6.0)
            key_pose        = np.eye(4)
            key_pose[:3, :3] = _look_at_rotation(
                eye=np.array([1.0, 1.5, 2.0]),
                target=np.zeros(3)
            )
            self._scene.add(key_light, pose=key_pose)

            # Fill light (cool, from left, soft)
            fill_light      = pyrender.DirectionalLight(
                color=np.array([0.6, 0.7, 1.0]), intensity=1.5
            )
            fill_pose        = np.eye(4)
            fill_pose[:3, :3] = _look_at_rotation(
                eye=np.array([-2.0, 0.0, 1.0]),
                target=np.zeros(3)
            )
            self._scene.add(fill_light, pose=fill_pose)

            # Rim light (from behind, separates model from background)
            rim_light      = pyrender.DirectionalLight(
                color=np.array([0.8, 0.85, 1.0]), intensity=2.0
            )
            rim_pose        = np.eye(4)
            rim_pose[:3, :3] = _look_at_rotation(
                eye=np.array([0.0, -0.5, -2.0]),
                target=np.zeros(3)
            )
            self._scene.add(rim_light, pose=rim_pose)

            self._pyrender_ok = True
            print("[Renderer] pyrender scene ready.")

        except Exception as exc:
            print(f"[Renderer] pyrender scene setup failed: {exc}")
            print("[Renderer] Falling back to wireframe renderer.")
            self._pyrender_ok = False

    def _build_transform(self) -> np.ndarray:
        """Compose scale × rotation × translation into a 4×4 matrix."""
        T = self._rot_matrix.copy()
        T[:3, :3] *= self.scale          # apply uniform scale
        T[:3,  3]  = self.translation
        return T

    def _apply_incremental_rotation(self, angle_y: float, angle_x: float) -> None:
        """
        Accumulate a small rotation around world Y (pan) and X (tilt).

        angle_y : radians, from horizontal hand motion
        angle_x : radians, from vertical   hand motion
        """
        # Rotation around world Y
        cy, sy = np.cos(angle_y), np.sin(angle_y)
        Ry = np.eye(4)
        Ry[0, 0] =  cy;  Ry[0, 2] = sy
        Ry[2, 0] = -sy;  Ry[2, 2] = cy

        # Rotation around world X
        cx, sx = np.cos(angle_x), np.sin(angle_x)
        Rx = np.eye(4)
        Rx[1, 1] = cx;  Rx[1, 2] = -sx
        Rx[2, 1] = sx;  Rx[2, 2] =  cx

        self._rot_matrix = Ry @ Rx @ self._rot_matrix

    def __del__(self):
        try:
            if self._offscreen is not None:
                self._offscreen.delete()
        except Exception:
            pass


# ── utility ───────────────────────────────────────────────────────────────────

def _look_at_rotation(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return a 3×3 rotation matrix for a camera at *eye* looking at *target*."""
    forward = target - eye
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        return np.eye(3)
    forward /= norm

    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    r_norm = np.linalg.norm(right)
    if r_norm < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= r_norm

    up = np.cross(right, forward)

    R = np.stack([right, up, -forward], axis=1)
    return R
