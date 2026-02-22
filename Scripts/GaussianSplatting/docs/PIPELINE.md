# Complete Pipeline Documentation

This document provides comprehensive documentation for the Cervical Spine CT to Gaussian Splatting pipeline.

## Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [Stage 1: DICOM Conversion](#stage-1-dicom-conversion)
3. [Stage 2: Volume Preprocessing](#stage-2-volume-preprocessing)
4. [Stage 3: Vertebrae Segmentation](#stage-3-vertebrae-segmentation)
5. [Stage 4: Fracture Detection](#stage-4-fracture-detection)
6. [Stage 5: Mesh Generation](#stage-5-mesh-generation)
7. [Stage 6: Point Cloud Processing](#stage-6-point-cloud-processing)
8. [Stage 7: Gaussian Splatting Training](#stage-7-gaussian-splatting-training)
9. [Stage 8: Visualization](#stage-8-visualization)
10. [API Reference](#api-reference)
11. [Troubleshooting](#troubleshooting)

---

## Pipeline Overview

```
DICOM → NIfTI → Preprocessed → Segmented → Mesh → Point Cloud → Gaussians → Visualization
  │        │          │            │          │         │            │            │
  ├── Metadata        ├── HU Window ├── C1-C7  ├── Faces ├── Normals  ├── Colors  └── Views
  └── Spacing         └── Resample  └── Masks  └── Smooth└── Features └── Opacities
```

### Data Flow

1. **Input**: DICOM series from CT scanner
2. **Intermediate**: NIfTI volumes (.nii.gz)
3. **Segmentation**: Binary masks per vertebra
4. **Mesh**: PLY/OBJ 3D meshes
5. **Point Cloud**: Sampled points with features
6. **Output**: Trained Gaussian Splatting model

---

## Stage 1: DICOM Conversion

### Purpose
Convert DICOM series to NIfTI format for standardized processing.

### Module: `src.preprocessing.dicom_loader` / `src.preprocessing.dicom_to_nifti`

```python
from src.preprocessing import DICOMLoader
from src.preprocessing.dicom_to_nifti import DICOMToNIfTIConverter, NIfTIInfo

# Load DICOM series
loader = DICOMLoader()
volume, metadata = loader.load_series("/path/to/dicom")

# Convert to NIfTI
converter = DICOMToNIfTIConverter(
    output_dtype="float32",
    compress=True,
    reorient=True,
    target_orientation="RAS"
)
result: NIfTIInfo = converter.convert(
    dicom_dir="/path/to/dicom",
    output_path="./nifti/volume.nii.gz"
)
print(result.shape, result.voxel_spacing)
```

### Metadata Extracted

| Field | Description |
|-------|-------------|
| `patient_id` | Patient identifier |
| `study_uid` | Study instance UID |
| `series_uid` | Series instance UID |
| `modality` | Image modality (CT) |
| `slice_thickness` | Z-axis spacing |
| `pixel_spacing` | XY spacing |
| `rescale_slope/intercept` | HU conversion |

### RSNA Dataset Structure

```
train_images/
├── 1.2.826.0.1.3680043.1001/    # Study UID
│   ├── 1.2.826.0.1.3680043.2001/  # Series UID
│   │   ├── 1.dcm
│   │   ├── 2.dcm
│   │   └── ...
```

---

## Stage 2: Volume Preprocessing

### Purpose
Prepare CT volumes for segmentation with optimal contrast and resolution.

### Module: `src.preprocessing`

### HU Windowing

Hounsfield Unit (HU) windowing enhances specific tissue types:

```python
from src.preprocessing.hu_windowing import HUWindowing, WindowPreset

# Apply bone window (default)
windowing = HUWindowing(window=WindowPreset.BONE)
volume = windowing.apply(volume)

# Custom window
windowing = HUWindowing(window_width=1800, window_level=400)
volume = windowing.apply(volume)
```

### Presets

| Preset | Center (HU) | Width (HU) | Target |
|--------|-------------|------------|--------|
| BONE | 400 | 1800 | Cortical/trabecular bone |
| SOFT_TISSUE | 50 | 400 | Muscles, organs |
| SPINE | 300 | 1500 | Balanced spine |

### Resampling

Standardize voxel spacing for consistent mesh quality:

```python
from src.preprocessing import VolumeResampler

resampler = VolumeResampler(
    target_spacing=(1.0, 1.0, 1.0),  # 1mm isotropic
    interpolation_order=3             # Cubic spline
)

volume, new_spacing, new_affine = resampler.resample(
    volume,
    current_spacing=(0.5, 0.5, 1.5),  # Current voxel spacing
    affine=affine
)
```

### Intensity Normalization

```python
from src.preprocessing import IntensityNormalizer

normalizer = IntensityNormalizer(method="minmax")
volume = normalizer.fit_transform(volume)  # [0, 1] range

# Or fit and transform separately
normalizer.fit(volume)
volume = normalizer.transform(volume)
```

---

## Stage 3: Vertebrae Segmentation

### Purpose
Segment individual cervical vertebrae (C1-C7) using deep learning.

### Module: `src.segmentation`

### TotalSegmentator Integration

```python
from src.segmentation import VertebraeSegmentor

segmentor = VertebraeSegmentor(
    method="totalsegmentator",
    fast=False,
    device="auto"
)

result = segmentor.segment(
    input_path="/path/to/volume.nii.gz",
    output_dir="./segmentation"
)

# result is a SegmentationResult dataclass
print(result.vertebrae_masks.keys())  # dict of name → ndarray
cervical_mask = result.get_cervical_mask()  # combined C1-C7
result.save("./segmentation")  # saves NIfTI files
```

### Vertebrae Label IDs

| Vertebra | TotalSegmentator ID |
|----------|---------------------|
| C1 | 1 |
| C2 | 2 |
| C3 | 3 |
| C4 | 4 |
| C5 | 5 |
| C6 | 6 |
| C7 | 7 |

### Postprocessing

```python
from src.segmentation import SegmentationPostprocessor

postprocessor = SegmentationPostprocessor(
    min_component_size=500,  # Remove small fragments
    fill_holes=True,         # Fill interior holes
    smooth=True,             # Morphological smoothing
    smooth_radius=2
)

cleaned_mask = postprocessor.process(binary_mask)
```

---

## Stage 4: Fracture Detection

### Purpose
Detect and localize fractures using annotation data or intensity analysis.

### Module: `src.fracture_detection`

### Annotation-Based Detection (RSNA)

```python
from src.fracture_detection import FractureDetector

detector = FractureDetector(
    method="annotation",
    annotations_path="/path/to/train.csv"
)

result = detector.detect(study_id="study_id_12345")

print(f"Fractured: {result.get_fractured_vertebrae()}")
print(f"Probabilities: {result.vertebra_probabilities}")
print(f"Highest risk: {result.get_highest_risk_vertebra()}")
```

### Intensity-Based Detection

```python
detector = FractureDetector(method="intensity")

result = detector.detect(
    ct_volume=volume,
    segmentation_masks=vertebrae_masks  # Dict of binary masks
)
```

### Fracture Localization

```python
from src.fracture_detection import FractureLocalizer

localizer = FractureLocalizer(
    gradient_threshold=0.5,
    intensity_threshold=0.7
)

heatmap = localizer.generate_heatmap(
    volume,
    vertebrae_masks,
    method="combined"  # gradient + intensity
)
```

### FractureResult Structure

```python
@dataclass
class FractureResult:
    vertebra_probabilities: Dict[str, float]   # {'C4': 0.85, 'C5': 0.72}
    patient_probability: float                 # Overall patient-level probability
    fracture_locations: Dict[str, np.ndarray]  # Optional spatial locations
    severity: Dict[str, FractureSeverity]      # Per-vertebra severity
    confidence: Dict[str, float]               # Per-vertebra confidence
    metadata: Dict                             # Additional info

    # Key methods:
    # get_fractured_vertebrae(threshold=0.5) → List[str]
    # get_highest_risk_vertebra() → Tuple[str, float]
    # to_dict() → Dict
    # save(output_path) → None
```

---

## Stage 5: Mesh Generation

### Purpose
Extract 3D surface meshes from segmentation masks.

### Module: `src.mesh_generation`

### Marching Cubes Extraction

```python
from src.mesh_generation import MarchingCubesExtractor, MeshData

extractor = MarchingCubesExtractor(
    method="lewiner",      # More robust than classic
    level=0.5,             # Isosurface threshold
    smooth_input=True,     # Gaussian blur before extraction
    sigma=0.5
)

mesh = extractor.extract(
    binary_mask.astype(np.float32),
    spacing=(1.0, 1.0, 1.0)
)

print(f"Vertices: {mesh.num_vertices}")
print(f"Faces: {mesh.num_faces}")
```

### Mesh Processing

```python
from src.mesh_generation import MeshProcessor

processor = MeshProcessor(
    smooth_iterations=10,
    smooth_method="taubin",  # Shape-preserving
    decimate_ratio=0.5,      # 50% reduction
    remove_small_components=True,
    min_component_size=100
)

processed_mesh = processor.process(mesh)
```

### Mesh Coloring

```python
from src.mesh_generation import color_mesh_by_label, color_mesh_by_fracture

# Color by vertebra label
mesh = color_mesh_by_label(mesh, label_id=3)  # C3

# Color by fracture probability
vertex_probs = np.array([...])  # Per-vertex probabilities
mesh = color_mesh_by_fracture(mesh, vertex_probs)
```

### File I/O

```python
from src.mesh_generation import save_mesh, load_mesh

save_mesh(mesh, "output.ply", file_format="ply")
mesh = load_mesh("output.ply")
```

---

## Stage 6: Point Cloud Processing

### Purpose
Generate dense point clouds with features for Gaussian initialization.

### Module: `src.point_cloud`

### Point Cloud Generation

```python
from src.point_cloud import PointCloudGenerator, PointCloud

generator = PointCloudGenerator(
    sampling_method="poisson_disk",  # Uniform distribution
    num_points=100000
)

# From mesh
point_cloud = generator.sample_from_mesh(mesh, with_colors=True)

# From volume
point_cloud = generator.sample_from_volume(
    binary_mask,
    spacing=(1.0, 1.0, 1.0)
)
```

### Feature Extraction

```python
from src.point_cloud import FeatureExtractor

extractor = FeatureExtractor(k_neighbors=30)

features = extractor.compute_features(point_cloud)
# Returns: curvature, planarity, sphericity, linearity, omnivariance, anisotropy
```

### Gaussian Initialization

```python
from src.point_cloud import GaussianInitializer, GaussianParameters

initializer = GaussianInitializer(
    sh_degree=3,           # Spherical harmonics degree
    initial_opacity=0.8,
    scale_method="neighbor"  # Based on neighbor distances
)

params = initializer.initialize(point_cloud)

# Access parameters
print(f"Positions: {params.positions.shape}")   # (N, 3)
print(f"Scales: {params.scales.shape}")         # (N, 3)
print(f"Rotations: {params.rotations.shape}")   # (N, 4) quaternions
print(f"Opacities: {params.opacities.shape}")   # (N,)
print(f"SH: {params.sh_coeffs.shape}")          # (N, (sh_degree+1)^2, 3)

# Export
params.to_ply("gaussians.ply")
```

---

## Stage 7: Gaussian Splatting Training

### Purpose
Train 3D Gaussian Splatting model for photorealistic rendering.

### Module: `src.gaussian_splatting`

### View Generation

```python
from src.gaussian_splatting import ViewGenerator, CameraParameters

generator = ViewGenerator(
    image_size=(800, 800),
    num_views=100
)

# Orbital cameras
cameras = generator.generate_cameras_orbit(
    center=mesh.centroid,
    radius=150.0,
    elevations=[-30, 0, 30, 60],
    num_azimuths=25
)

# Render views
images = generator.render_views(
    mesh,
    cameras,
    output_dir="./views/images"
)

# Save camera data
generator.save_camera_data(
    cameras,
    "./views/transforms.json",
    format="transforms"  # NeRF-style format
)
```

### Training

```python
from src.gaussian_splatting import GaussianSplattingTrainer, TrainingConfig

config = TrainingConfig(
    num_iterations=30000,
    lr_position=0.00016,
    lr_feature=0.0025,
    lr_opacity=0.05,
    lr_scaling=0.005,
    lr_rotation=0.001,
    
    # Densification
    densify_interval=100,
    densify_start=500,
    densify_stop=15000,
    densify_grad_threshold=0.0002,
    
    # Pruning
    prune_interval=100,
    min_opacity=0.005,
    
    # Loss
    ssim_weight=0.2,
    
    device="cuda"
)

trainer = GaussianSplattingTrainer(config, output_dir="./gsplat")
trainer.setup(initial_params, images, cameras)

results = trainer.train()

print(f"Final loss: {results['final_loss']}")
print(f"Gaussians: {results['num_gaussians']}")
```

### Rendering

```python
from src.gaussian_splatting import GaussianRenderer

renderer = GaussianRenderer()
renderer.load_model("./gsplat/final_gaussians.ply")

# Single image
image = renderer.render(camera_params)

# Orbit animation
renderer.render_orbit_animation(
    "orbit.mp4",
    center=mesh.centroid,
    radius=150.0,
    num_frames=120,
    fps=30
)
```

---

## Stage 8: Visualization

### Purpose
Visualize all pipeline stages with interactive controls.

### Module: `src.visualization`

### Volume Viewer

```python
from src.visualization import VolumeViewer

viewer = VolumeViewer(volume, spacing=(1, 1, 1))

# Slice views
fig = viewer.show_multi_slice(num_slices=9, axis=0)

# 3D rendering
viewer.show_3d(opacity_threshold=0.1)
```

### Mesh Viewer

```python
from src.visualization import MeshViewer

viewer = MeshViewer()

# Add meshes
viewer.add_mesh("C1", mesh_c1, color=(0.2, 0.4, 0.8))
viewer.add_mesh("C2", mesh_c2, color=(0.3, 0.5, 0.7))

# Highlight fractures
viewer.highlight_fractures({"C5": 0.85, "C6": 0.72})

# Multi-view render
viewer.render_multi_view(output_dir="./renders")

# Interactive
viewer.show()
```

### Splat Viewer

```python
from src.visualization import SplatViewer

viewer = SplatViewer()
viewer.load_model("./gsplat/final_gaussians.ply")

# Point visualization
viewer.show_as_points(point_size=2)

# Rendered view
viewer.show_rendered_view(image_size=(1024, 768))

# Compare with ground truth
metrics = viewer.compare_with_ground_truth(gt_images)
```

### Interactive Viewer

```python
from src.visualization import InteractiveViewer

viewer = InteractiveViewer(window_size=(1400, 800))

# Load data
viewer.load_volume("/path/to/volume.nii.gz")
viewer.load_mesh("/path/to/mesh.ply")
viewer.load_gaussians("/path/to/gaussians.ply")

# Panel view
viewer.create_panel_view(output_path="panel.png")

# Comparison
viewer.create_comparison_view(
    gsplat_model="./gsplat",
    mesh_file="./mesh.ply",
    output_path="comparison.png"
)
```

---

## API Reference

### Core Classes

| Class | Module | Description |
|-------|--------|-------------|
| `DICOMLoader` | preprocessing | Load DICOM series |
| `HUWindowing` | preprocessing | HU window application |
| `VolumeResampler` | preprocessing | Volume resampling |
| `VertebraeSegmentor` | segmentation | TotalSegmentator wrapper |
| `FractureDetector` | fracture_detection | Fracture detection |
| `MarchingCubesExtractor` | mesh_generation | Surface extraction |
| `MeshProcessor` | mesh_generation | Mesh operations |
| `PointCloudGenerator` | point_cloud | Point sampling |
| `GaussianInitializer` | point_cloud | Gaussian params init |
| `ViewGenerator` | gaussian_splatting | Camera/view generation |
| `GaussianSplattingTrainer` | gaussian_splatting | Training loop |
| `GaussianRenderer` | gaussian_splatting | Rendering |
| `VolumeViewer` | visualization | Volume display |
| `MeshViewer` | visualization | Mesh display |
| `SplatViewer` | visualization | Gaussian display |

### Key Dataclasses

| Dataclass | Fields |
|-----------|--------|
| `NIfTIInfo` | filepath, shape, voxel_spacing, orientation, dtype, affine |
| `CTWindow` | window_width, window_level, name, min_hu, max_hu |
| `SegmentationResult` | combined_mask, vertebrae_masks, vertebrae_labels, affine, spacing |
| `FractureResult` | vertebra_probabilities, patient_probability, fracture_locations, severity, confidence |
| `MeshData` | vertices, faces, normals, colors |
| `PointCloud` | positions, normals, colors, features, labels |
| `GaussianParameters` | positions, scales, rotations, opacities, sh_coeffs |
| `CameraParameters` | position, target, up, fov, width, height, view_matrix, proj_matrix |
| `TrainingConfig` | All training hyperparameters |

---

## Troubleshooting

### Common Issues

#### TotalSegmentator Installation
```bash
pip install TotalSegmentator
totalsegmentator --help  # Verify installation
```

#### CUDA Out of Memory
- Reduce `num_points` in Gaussian initialization
- Lower `num_iterations` or use gradient checkpointing
- Process vertebrae individually

#### Empty Mesh
- Check segmentation mask has sufficient voxels (>100)
- Verify spacing values are correct
- Try lower marching cubes level (e.g., 0.3)

#### gsplat Import Error
```bash
pip install gsplat --upgrade
# Or build from source for custom CUDA
```

### Memory Requirements

| Stage | RAM | VRAM |
|-------|-----|------|
| DICOM Loading | 4GB | - |
| Preprocessing | 8GB | - |
| Segmentation | 12GB | 6GB |
| Mesh Generation | 4GB | - |
| View Generation | 8GB | 4GB |
| GSplat Training | 16GB | 8GB |

### Performance Tips

1. Use GPU for all deep learning operations
2. Process multiple studies in parallel (preprocessing/mesh)
3. Reduce view count for faster training
4. Use lower SH degree (1-2) for faster rendering
