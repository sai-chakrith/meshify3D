# Configuration Reference

> Complete YAML configuration reference for every pipeline stage.

---

## Table of Contents

1. [Preprocessing](#preprocessing)
2. [Segmentation](#segmentation)
3. [Mesh Generation](#mesh-generation)
4. [Gaussian Splatting Training](#gaussian-splatting-training)
5. [NeRF Training](#nerf-training)
6. [Visualization](#visualization)

Config files live in `configs/`:

```
configs/
├── preprocessing.yaml
├── segmentation.yaml
├── mesh_generation.yaml
├── gsplat_training.yaml
├── nerf_training.yaml
└── visualization.yaml
```

---

## Preprocessing

**File:** `configs/preprocessing.yaml`

### DICOM Loading

```yaml
dicom:
  # Validate DICOM headers before loading
  validate: true
  # Required modality
  modality: CT
  # Rescale to Hounsfield Units automatically
  rescale_to_hu: true
```

### HU Windowing

```yaml
windowing:
  # Preset: BONE, SOFT_TISSUE, SPINE, or custom
  preset: BONE
  # Custom window (overrides preset if set)
  custom:
    center: 400
    width: 1800
  # Clip values outside window
  clip: true
```

**Preset Reference:**

| Preset | Center (HU) | Width (HU) | Range |
|--------|-------------|------------|-------|
| `BONE` | 400 | 1800 | [−500, 1300] |
| `SOFT_TISSUE` | 50 | 400 | [−150, 250] |
| `SPINE` | 300 | 1500 | [−450, 1050] |

### Resampling

```yaml
resampling:
  # Target isotropic spacing (mm)
  target_spacing: [1.0, 1.0, 1.0]
  # Interpolation order (1=linear, 3=cubic)
  order: 3
  # Anti-aliasing filter before downsampling
  anti_aliasing: true
```

### Intensity Normalisation

```yaml
normalization:
  # Method: minmax, zscore, percentile
  method: minmax
  # Percentile clipping (for percentile method)
  lower_percentile: 0.5
  upper_percentile: 99.5
```

---

## Segmentation

**File:** `configs/segmentation.yaml`

```yaml
segmentor:
  # TotalSegmentator task
  task: vertebrae_body
  # Device: gpu, cpu
  device: gpu
  # Fast mode (lower accuracy, 5× faster)
  fast: false
  # Multilabel output (all vertebrae in one mask)
  multilabel: true

# Target vertebrae
vertebrae:
  labels:
    C1: 26
    C2: 27
    C3: 28
    C4: 29
    C5: 30
    C6: 31
    C7: 32

# Postprocessing
postprocessing:
  # Remove connected components smaller than N voxels
  min_component_size: 500
  # Fill interior holes
  fill_holes: true
  # Morphological smoothing
  smooth: true
  smooth_radius: 2
  # Binary closing to merge fragments
  close_radius: 1
```

---

## Mesh Generation

**File:** `configs/mesh_generation.yaml`

### Marching Cubes

```yaml
marching_cubes:
  # Algorithm: lewiner (recommended) or classic
  method: lewiner
  # Isosurface threshold
  level: 0.5
  # Gaussian blur before extraction
  smooth_input: true
  sigma: 0.5
  # Step size (1 = full resolution, 2 = half)
  step_size: 1
```

### Mesh Processing

```yaml
processing:
  # Smoothing
  smooth:
    enabled: true
    method: taubin          # taubin, laplacian, humphrey
    iterations: 10
    # Taubin parameters
    lambda_factor: 0.5
    mu_factor: -0.53

  # Decimation
  decimate:
    enabled: true
    method: quadric         # quadric, edge_collapse
    target_ratio: 0.5       # Keep 50% of faces

  # Small component removal
  remove_small_components: true
  min_component_size: 100   # faces

  # Hole filling
  fill_holes: true
  max_hole_edges: 50
```

### Colouring

```yaml
coloring:
  # Per-vertebra colour palette
  vertebra_colors:
    C1: [0.2, 0.4, 0.8]
    C2: [0.3, 0.5, 0.7]
    C3: [0.2, 0.6, 0.9]
    C4: [0.4, 0.6, 0.8]
    C5: [0.3, 0.7, 0.7]
    C6: [0.2, 0.5, 0.8]
    C7: [0.4, 0.4, 0.9]

  # Fracture overlay
  fracture:
    color: [1.0, 0.3, 0.3]  # Red
    opacity_boost: 1.5
```

---

## Gaussian Splatting Training

**File:** `configs/gsplat_training.yaml`

### Model

```yaml
model:
  init_num_gaussians: 100000
  sh_degree: 3               # Spherical harmonics order (0–3)
  init_opacity: 0.1
  init_scale: 0.001
  background_color: [0.0, 0.0, 0.0]
```

### Point Cloud Initialisation

```yaml
point_cloud:
  source: mesh_sampling       # mesh_sampling, random, structure_from_motion
  mesh_sampling:
    num_points: 100000
    method: weighted           # uniform, poisson_disk, weighted
    curvature_weight: true
    fracture_density_multiplier: 3.0
```

### Synthetic Views

```yaml
synthetic_views:
  num_views: 100
  camera_placement:
    method: sphere
    distance_scale: 2.5
    elevation_range: [-60, 60]
    azimuth_range: [0, 360]
  rendering:
    width: 800
    height: 800
    fov: 60
    near: 0.1
    far: 100.0
```

### Training

```yaml
training:
  iterations: 30000
  learning_rate:
    position: 0.00016
    feature: 0.0025
    opacity: 0.05
    scaling: 0.005
    rotation: 0.001
    decay:
      enabled: true
      final_lr_ratio: 0.01
      decay_start: 15000
  optimizer:
    type: adam
    betas: [0.9, 0.999]
    eps: 1.0e-15
  batch_size: 1
```

### Densification & Pruning

```yaml
densification:
  enabled: true
  start_iter: 500
  end_iter: 15000
  interval: 100
  grad_threshold: 0.0002
  min_opacity: 0.005
  screen_size_threshold: 20
  max_gaussians: 500000

pruning:
  enabled: true
  opacity_threshold: 0.005
  max_screen_size: 100
  interval: 100
```

### Loss Functions

```yaml
loss:
  l1:
    weight: 0.8
  ssim:
    weight: 0.2
    window_size: 11
  depth:
    weight: 0.1
    enabled: true
  normal:
    weight: 0.05
    enabled: true
  opacity_reg:
    weight: 0.01
    target: sparse
  scale_reg:
    weight: 0.01
    max_scale: 0.1
```

### Medical-Specific

```yaml
medical:
  ct_coloring:
    enabled: true
    colormap: bone
    hu_range: [-500, 1300]
  fracture_aware:
    enabled: true
    fracture_density_weight: 2.0
    fracture_opacity_boost: 1.5
    highlight_color: [1.0, 0.3, 0.3]
  anatomical:
    preserve_details: true
    min_feature_size: 1.0     # mm
```

### Checkpointing & Logging

```yaml
checkpointing:
  save_interval: 5000
  keep_last_n: 3
  save_best: true
  best_metric: psnr

logging:
  log_interval: 100
  tensorboard: true
  wandb: false
  log_images: true
  log_images_interval: 1000

evaluation:
  eval_interval: 5000
  metrics: [psnr, ssim, lpips]
  num_eval_views: 10

hardware:
  device: auto
  gpu_id: 0
  mixed_precision: true
```

---

## NeRF Training

**File:** `configs/nerf_training.yaml`

### Method Selection

```yaml
method: nerfacto             # nerfacto or opennerf
```

### Model Architecture

```yaml
model:
  num_proposal_samples_per_ray: [256, 96]
  num_nerf_samples_per_ray: 48
  proposal_update_every: 5
  proposal_warmup: 5000
  max_res: 2048
  log2_hashmap_size: 19
  hidden_dim: 64
  hidden_dim_color: 64
  hidden_dim_transient: 64
  appearance_embed_dim: 32
  near_plane: 0.05
  far_plane: 1000.0
  background_color: black
```

### OpenNeRF Feature Field

```yaml
opennerf:
  feature_source: clip         # clip, dino, or both
  feature_dim: 512
  feature_field_hidden_dim: 128
  feature_field_num_layers: 3
  feature_loss_weight: 0.01
  clip_model: ViT-B/32
  dino_model: dino_vits16
  precomputed_features_dir: null
```

### Training

```yaml
training:
  max_num_iterations: 30000
  learning_rate:
    init: 0.01
    final: 0.0001
  optimizer:
    type: adam
    betas: [0.9, 0.999]
    eps: 1.0e-15
  scheduler:
    type: cosine_decay
    max_steps: 30000
  steps_per_eval_image: 500
  steps_per_save: 5000
  train_split_fraction: 0.9
  downscale_factor: 1
```

### Loss

```yaml
loss:
  rgb_loss_weight: 1.0
  interlevel_loss_mult: 1.0
  distortion_loss_mult: 0.002
  orientation_loss_mult: 0.0001
  pred_normal_loss_mult: 0.001
  depth_loss_mult: 0.001
  use_depth_supervision: true
```

### Export

```yaml
export:
  pointcloud:
    num_points: 1000000
    remove_outliers: true
    normal_method: open3d
  mesh:
    resolution: 256
    threshold: 0.5
    simplify_mesh: true
    target_faces: 200000
```

---

## Visualization

**File:** `configs/visualization.yaml`

```yaml
viewer:
  window_size: [1400, 800]
  background_color: [0.1, 0.1, 0.1]

volume:
  colormap: bone
  opacity_transfer: sigmoid
  slice_axis: axial

mesh:
  edge_visibility: false
  lighting:
    ambient: 0.3
    diffuse: 0.6
    specular: 0.3

splat:
  point_size: 2
  colormap: coolwarm
  render_resolution: [1024, 768]

output:
  panel_layout: [2, 3]        # rows × cols
  dpi: 150
  format: png
```

---

## Environment Variables

Used by the Medical LLM and Azure Functions:

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | — | Google Gemini API key for VLM |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `LLM_PROVIDER` | `gemini` | `gemini` or `ollama` |
| `LLM_MODEL` | `gemini-1.5-pro` | Model name |
| `AZURE_FUNCTIONS_ENVIRONMENT` | `Development` | Azure env |

---

## CLI Flags (run_pipeline.py)

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | required | DICOM directory or NIfTI file |
| `--output` | required | Output directory |
| `--annotations` | `None` | RSNA annotations CSV |
| `--study-id` | `None` | Study ID for annotation lookup |
| `--method` | `gsplat` | `gsplat`, `nerf`, or `both` |
| `--nerf-method` | `nerfacto` | `nerfacto` or `opennerf` |
| `--skip-steps` | `[]` | Steps to skip |
| `--only-steps` | `None` | Only run these steps |
| `--num-gsplat-iterations` | `30000` | GSplat training budget |
| `--num-nerf-iterations` | `30000` | NeRF training budget |
| `--device` | `cuda` | `cuda` or `cpu` |
| `--verbose` | `false` | Verbose output |
