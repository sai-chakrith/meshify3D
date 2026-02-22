# API Reference

> Complete class and function reference for all `src/` modules.

---

## Table of Contents

- [preprocessing](#preprocessing)
- [segmentation](#segmentation)
- [fracture_detection](#fracture-detection)
- [mesh_generation](#mesh-generation)
- [point_cloud](#point-cloud)
- [gaussian_splatting](#gaussian-splatting)
- [nerf](#nerf)
- [visualization](#visualization)

---

## preprocessing

Handles DICOM loading, NIfTI conversion, HU windowing, resampling, and intensity normalisation.

### `DICOMLoader`

```python
from src.preprocessing import DICOMLoader
```

| Method | Arguments | Returns | Description |
|--------|-----------|---------|-------------|
| `load_series(path)` | `path: str` | `(volume: ndarray, metadata: dict)` | Load a DICOM series directory |
| `load_single(path)` | `path: str` | `(slice: ndarray, metadata: dict)` | Load a single DICOM file |
| `get_metadata(path)` | `path: str` | `dict` | Extract metadata without loading pixels |

### `DICOMToNIfTIConverter`

```python
from src.preprocessing.dicom_to_nifti import DICOMToNIfTIConverter, NIfTIInfo
```

| Method | Arguments | Returns |
|--------|-----------|--------|
| `__init__(output_dtype, compress, reorient, target_orientation)` | `output_dtype: str = "float32", compress: bool = True, reorient: bool = True, target_orientation: str = "RAS"` | — |
| `convert(dicom_dir, output_path, series_uid, method)` | `dicom_dir: str, output_path: str, series_uid: str = None, method: str = "sitk"` | `NIfTIInfo` |

**`NIfTIInfo` dataclass:** `filepath`, `shape`, `voxel_spacing`, `orientation`, `dtype`, `affine`

### `HUWindowing`

```python
from src.preprocessing.hu_windowing import HUWindowing, WindowPreset, CTWindow
```

| Method | Arguments | Returns |
|--------|-----------|--------|
| `__init__(window, window_width, window_level, output_range, clip)` | `window: CTWindow|WindowPreset|str = None, window_width: float = None, window_level: float = None, output_range: tuple = (0.0, 1.0), clip: bool = True` | — |
| `apply(volume, inplace)` | `volume: ndarray, inplace: bool = False` | `ndarray` |
| `apply_multiple(volume, windows)` | `volume: ndarray, windows: list` | `Dict[str, ndarray]` |

**`WindowPreset` enum:** `BONE`, `SOFT_TISSUE`, `SPINE`, `BRAIN`, `LUNG`, `ABDOMEN`, `LIVER`, `MEDIASTINUM`

**`CTWindow` dataclass:** `window_width`, `window_level`, `name`; properties: `min_hu`, `max_hu`

### `VolumeResampler`

```python
from src.preprocessing import VolumeResampler
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(target_spacing, interpolation_order, anti_aliasing, padding_value)` | `target_spacing: tuple = (1.0, 1.0, 1.0), interpolation_order: int = 1, anti_aliasing: bool = True, padding_value: float = -1000` | — |
| `resample(volume, current_spacing, affine)` | `volume: ndarray, current_spacing: tuple, affine: ndarray = None` | `(volume, new_spacing, updated_affine)` |

### `IntensityNormalizer`

```python
from src.preprocessing import IntensityNormalizer
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(method, output_range, clip_outliers, clip_percentiles)` | `method: str = "minmax", output_range: tuple = (0.0, 1.0), clip_outliers: bool = True, clip_percentiles: tuple = (0.5, 99.5)` | — |
| `fit(volume, mask)` | `volume: ndarray, mask: ndarray = None` | `self` |
| `transform(volume, inplace)` | `volume: ndarray, inplace: bool = False` | `ndarray` — normalised volume |
| `fit_transform(volume, mask, inplace)` | `volume: ndarray, mask: ndarray = None, inplace: bool = False` | `ndarray` — normalised volume |

---

## segmentation

Vertebrae segmentation via TotalSegmentator with morphological postprocessing.

### `VertebraeSegmentor`

```python
from src.segmentation import VertebraeSegmentor
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(method, fast, device, target_structures, multilabel)` | `method: str = "totalsegmentator", fast: bool = False, device: str = "auto", target_structures: list = CERVICAL_VERTEBRAE, multilabel: bool = True` | — |
| `segment(input_path, affine, output_dir)` | `input_path: str|Path|ndarray, affine: ndarray = None, output_dir: str = None` | `SegmentationResult` |

### `SegmentationResult` (dataclass)

| Field | Type | Description |
|-------|------|-------------|
| `combined_mask` | `ndarray` | Combined binary mask |
| `vertebrae_masks` | `Dict[str, ndarray]` | Per-vertebra masks |
| `vertebrae_labels` | `Dict[str, int]` | Label ID mapping |
| `affine` | `ndarray (4, 4)` | Affine matrix |
| `spacing` | `tuple` | Voxel spacing |

Methods: `get_cervical_mask()` → combined C1-C7, `save(output_dir)` → NIfTI files

### `SegmentationPostprocessor`

```python
from src.segmentation import SegmentationPostprocessor
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(min_component_size, fill_holes, smooth, smooth_radius)` | all optional kwargs | — |
| `process(mask)` | `mask: ndarray` (binary) | `ndarray` — cleaned mask |

---

## fracture_detection

Fracture detection from RSNA annotations or volumetric intensity analysis.

### `FractureDetector`

```python
from src.fracture_detection import FractureDetector
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(method, threshold, device, annotations_path)` | `method: str = "annotation", threshold: float = 0.5, device: str = "auto", annotations_path: str = None` | — |
| `detect(ct_volume, segmentation_masks, study_id, spacing)` | `ct_volume: ndarray = None, segmentation_masks: dict = None, study_id: str = None, spacing: tuple = (1,1,1)` | `FractureResult` |

### `FractureLocalizer`

```python
from src.fracture_detection import FractureLocalizer
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(gradient_threshold, intensity_threshold)` | floats | — |
| `generate_heatmap(volume, masks, method)` | `volume, masks, method: str` | `ndarray` — probability heatmap |
| `localize(volume, mask)` | `volume, mask: ndarray` | `dict` — fracture regions |

### `FractureResult` (dataclass)

| Field | Type | Description |
|-------|------|-------------|
| `vertebra_probabilities` | `Dict[str, float]` | Per-vertebra fracture probability |
| `patient_probability` | `float` | Overall patient-level probability |
| `fracture_locations` | `Dict[str, ndarray]` | Spatial fracture locations |
| `severity` | `Dict[str, FractureSeverity]` | Per-vertebra severity |
| `confidence` | `Dict[str, float]` | Per-vertebra confidence |
| `metadata` | `Dict` | Additional information |

Methods: `get_fractured_vertebrae(threshold=0.5)` → `List[str]`, `get_highest_risk_vertebra()` → `(str, float)`, `to_dict()`, `save(path)`

---

## mesh_generation

Surface extraction via Marching Cubes with smoothing, decimation, and colouring.

### `MarchingCubesExtractor`

```python
from src.mesh_generation import MarchingCubesExtractor
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(method, level, smooth_input, sigma)` | `method="lewiner", level=0.5, smooth_input=True, sigma=0.5` | — |
| `extract(volume, spacing)` | `volume: ndarray (float32), spacing: tuple` | `MeshData` |

### `MeshProcessor`

```python
from src.mesh_generation import MeshProcessor
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(smooth_iterations, smooth_method, decimate_ratio, ...)` | kwargs | — |
| `process(mesh)` | `mesh: MeshData` | `MeshData` — smoothed/decimated |

### `MeshData` (dataclass)

| Field | Type | Description |
|-------|------|-------------|
| `vertices` | `ndarray (N, 3)` | Vertex positions |
| `faces` | `ndarray (M, 3)` | Triangle indices |
| `normals` | `ndarray (N, 3)` | Vertex normals |
| `colors` | `ndarray (N, 3\|4)` | Vertex colours (RGB or RGBA) |
| `num_vertices` | `int` | Vertex count |
| `num_faces` | `int` | Face count |

### Convenience Functions

```python
from src.mesh_generation import save_mesh, load_mesh, merge_meshes

save_mesh(mesh, "output.ply")
mesh = load_mesh("output.ply")
merged = merge_meshes([mesh_c1, mesh_c2, mesh_c3])
```

---

## point_cloud

Point cloud sampling from meshes/volumes, feature extraction, and Gaussian parameter initialisation.

### `PointCloudGenerator`

```python
from src.point_cloud import PointCloudGenerator
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(sampling_method, num_points, ...)` | `sampling_method="poisson_disk", num_points=100000` | — |
| `sample_from_mesh(mesh, with_colors)` | `mesh, with_colors: bool = False` | `PointCloud` |
| `sample_from_volume(volume, spacing, threshold)` | `volume: ndarray, spacing: tuple, threshold: float` | `PointCloud` |
| `sample_from_mask(mask, spacing, surface_only)` | `mask: ndarray, spacing, surface_only: bool` | `PointCloud` |

### `PointCloud` (dataclass)

| Field | Type | Description |
|-------|------|-------------|
| `positions` | `ndarray (N, 3)` | Point positions |
| `normals` | `ndarray (N, 3)` | Surface normals |
| `colors` | `ndarray (N, 3\|4)` | Point colours |
| `features` | `ndarray (N, D)` | Computed features |
| `intensities` | `ndarray (N,)` | CT intensity values |
| `labels` | `ndarray (N,)` | Vertebra labels |
| `num_points` | `int` | Point count |

Methods: `save(path)`, `load(path)` (class method), `subsample(n)`

### `FeatureExtractor`

```python
from src.point_cloud import FeatureExtractor
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `compute_features(point_cloud)` | `point_cloud: PointCloud` | `ndarray` — per-point features |

Features computed: curvature, planarity, sphericity, linearity, omnivariance, anisotropy.

### `GaussianInitializer`

```python
from src.point_cloud import GaussianInitializer
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(sh_degree, initial_opacity, scale_method)` | `sh_degree=3, initial_opacity=0.8, scale_method="neighbor"` | — |
| `initialize(point_cloud)` | `point_cloud: PointCloud` | `GaussianParameters` |

### `GaussianParameters` (dataclass)

| Field | Type | Shape |
|-------|------|-------|
| `positions` | `ndarray` | `(N, 3)` |
| `scales` | `ndarray` | `(N, 3)` |
| `rotations` | `ndarray` | `(N, 4)` — quaternions |
| `opacities` | `ndarray` | `(N,)` |
| `sh_coeffs` | `ndarray` | `(N, (deg+1)², 3)` |
| `num_gaussians` | `int` | — |

Methods: `to_ply(path)`, `from_ply(path)` (class method)

---

## gaussian_splatting

View generation, 3DGS training with densification/pruning, and real-time rendering.

### `CameraParameters` (dataclass)

```python
from src.gaussian_splatting import CameraParameters
```

| Field | Type | Default |
|-------|------|---------|
| `position` | `ndarray (3,)` | — |
| `target` | `ndarray (3,)` | — |
| `up` | `ndarray (3,)` | — |
| `fov` | `float` | — |
| `width` | `int` | — |
| `height` | `int` | — |
| `near` | `float` | `0.01` |
| `far` | `float` | `100.0` |

Methods: `get_view_matrix()` → 4×4, `get_projection_matrix()` → 4×4, `get_intrinsics()` → 3×3

### `ViewGenerator`

```python
from src.gaussian_splatting import ViewGenerator
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(image_size, num_views, camera_distance, fov, ...)` | kwargs | — |
| `generate_cameras_orbit(center, radius, elevations, num_azimuths)` | ndarray, float, list, int | `List[CameraParameters]` |
| `generate_cameras_random(center, radius, num_cameras)` | ndarray, float, int | `List[CameraParameters]` |
| `render_views(mesh, cameras, output_dir, return_images)` | mesh, list, path, bool | `List[ndarray]` |
| `save_camera_data(cameras, output_path, format)` | list, path, str | `None` |

### `TrainingConfig` (dataclass)

See [CONFIGURATION.md](CONFIGURATION.md#gaussian-splatting) for all 30+ fields.

Key fields: `num_iterations` (30000), `lr_position` (0.00016), `densify_grad_threshold` (0.0002), `lambda_dssim` (0.2), `sh_degree` (3), `device` ("cuda").

### `GaussianSplattingTrainer`

```python
from src.gaussian_splatting import GaussianSplattingTrainer, TrainingConfig
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(config, output_dir)` | `TrainingConfig, Path` | — |
| `setup(initial_params, images, cameras)` | `GaussianParameters, List[ndarray], List[CameraParameters]` | `None` |
| `train()` | — | `dict` — `{"final_loss", "num_gaussians", "training_time"}` |

### `GaussianRenderer`

```python
from src.gaussian_splatting import GaussianRenderer
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `load_model(path)` | `str \| Path` (.pt, .ply, .npz) | `None` |
| `render(camera)` | `CameraParameters` | `ndarray (H, W, 3) uint8` |
| `render_orbit(center, radius, num_frames, elevation, image_size)` | assorted | `List[ndarray]` |

### Convenience Functions

```python
from src.gaussian_splatting import render_view, render_video, render_multi_view, generate_orbit_views

image = render_view(model_path, camera, output_path=None)
render_video(model_path, output_path, center, radius, num_frames=120, fps=30)
render_multi_view(mesh, output_dir, num_views=100, image_size=(800, 800))
cameras = generate_orbit_views(center, radius, num_views=100, image_size=(800, 800))
```

---

## nerf

OpenNeRF / Nerfacto training and rendering via nerfstudio.

### `NerfDatasetAdapter`

```python
from src.nerf import NerfDatasetAdapter
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(output_dir)` | `str \| Path` | — |
| `from_pipeline_cameras(cameras, images, copy_images)` | `List[CameraParameters], List[ndarray], bool` | `Path` — transforms.json |
| `from_existing_transforms(transforms_path, images_dir, image_width, image_height)` | paths + ints | `Path` — converted transforms.json |
| `add_train_val_split(val_ratio, seed)` | `float, int` | `(Path, Path)` — train/val paths |
| `get_scene_bounds()` | — | `(ndarray, ndarray)` — min/max corners |

### `NerfTrainingConfig` (dataclass)

```python
from src.nerf import NerfTrainingConfig
```

Key fields:

| Field | Type | Default |
|-------|------|---------|
| `method` | `str` | `"nerfacto"` |
| `max_num_iterations` | `int` | `30000` |
| `num_nerf_samples_per_ray` | `int` | `48` |
| `hidden_dim` | `int` | `64` |
| `max_res` | `int` | `2048` |
| `log2_hashmap_size` | `int` | `19` |
| `lr_init` | `float` | `0.01` |
| `lr_final` | `float` | `0.0001` |
| `feature_dim` | `int` | `512` |
| `feature_loss_weight` | `float` | `0.01` |
| `device` | `str` | `"cuda"` |
| `mixed_precision` | `bool` | `True` |
| `viewer_enabled` | `bool` | `False` |

### `OpenNerfTrainer`

```python
from src.nerf import OpenNerfTrainer
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `__init__(config, output_dir)` | `NerfTrainingConfig, Path` | — |
| `setup_from_transforms(transforms_path, images_dir, experiment_name)` | paths, str | `None` |
| `setup_from_pipeline(cameras, images, experiment_name)` | lists, str | `None` |
| `train()` | — | `dict` — results |
| `get_latest_checkpoint()` | — | `Optional[Path]` |
| `export_pointcloud(output_path, num_points)` | `Path, int` | `Path` |
| `export_mesh(output_path, resolution)` | `Path, int` | `Path` |

### `NerfRenderer`

```python
from src.nerf import NerfRenderer
```

| Method | Arguments | Returns |
|--------|-----------|---------|
| `load_model(path)` | `str \| Path` (dir or config.yml) | `None` |
| `render(camera, render_features)` | `CameraParameters, bool` | `ndarray` or `dict` |
| `render_orbit(center, radius, num_frames, elevation, image_size)` | assorted | `List[ndarray]` |
| `render_orbit_video(output_path, center, radius, ...)` | assorted | `Path` |
| `query_features(points)` | `ndarray (N, 3)` | `Optional[ndarray (N, D)]` |
| `query_text(text_query, camera)` | `str, CameraParameters` | `Optional[ndarray (H, W)]` |

### Convenience Functions

```python
from src.nerf import train_nerf, render_nerf_view, render_nerf_video

results = train_nerf(data_dir, output_dir, method="nerfacto", max_iterations=30000)
image = render_nerf_view(model_path, camera, output_path=None)
render_nerf_video(model_path, output_path, center, radius, num_frames=120, fps=30)
```

---

## visualization

Volume, mesh, Gaussian, and combined viewers with interactive controls.

### `VolumeViewer`

| Method | Description |
|--------|-------------|
| `__init__(volume, spacing)` | Load volume for viewing |
| `show_multi_slice(num_slices, axis)` | Multi-slice 2D figure |
| `show_3d(opacity_threshold)` | 3D volume rendering |

### `MeshViewer`

| Method | Description |
|--------|-------------|
| `add_mesh(name, mesh, color)` | Add a named mesh |
| `highlight_fractures(confidences)` | Colour-code fracture regions |
| `render_multi_view(output_dir)` | Save multi-view renders |
| `show()` | Launch interactive window |

### `SplatViewer`

| Method | Description |
|--------|-------------|
| `load_model(path)` | Load Gaussian PLY |
| `show_as_points(point_size)` | Point-cloud view |
| `show_rendered_view(image_size)` | Rendered splatting view |
| `compare_with_ground_truth(gt_images)` | Compute PSNR/SSIM |

### `InteractiveViewer`

| Method | Description |
|--------|-------------|
| `load_volume(path)` | Load NIfTI volume |
| `load_mesh(path)` | Load PLY mesh |
| `load_gaussians(path)` | Load Gaussian model |
| `create_panel_view(output_path)` | Save combined panel PNG |
| `create_comparison_view(gsplat_model, mesh_file, output_path)` | Side-by-side comparison |
