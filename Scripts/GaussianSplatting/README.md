# Cervical Spine CT to Gaussian Splatting Pipeline

<p align="center">
  <b>End-to-end pipeline for cervical spine CT visualization using 3D Gaussian Splatting</b>
</p>

## 🎯 Overview

This pipeline processes cervical spine CT scans from the **RSNA 2022 Cervical Spine Fracture Detection** dataset and generates high-quality 3D Gaussian Splatting visualizations. The pipeline includes:

- **DICOM preprocessing** with HU windowing and intensity normalization
- **Vertebrae segmentation** using TotalSegmentator (C1-C7)
- **Fracture detection** using annotation data and intensity analysis
- **Mesh generation** via Marching Cubes with adaptive smoothing
- **3D Gaussian Splatting** for photorealistic rendering
- **Interactive visualization** with multi-modal display

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU acceleration)
- 16GB+ RAM recommended
- 8GB+ VRAM for training

### Installation

```bash
# Clone or navigate to the project
cd GaussianSplatting

# Create conda environment
conda env create -f environment.yml
conda activate gsplat-spine

# Install package in development mode
pip install -e .
```

### Basic Usage

```bash
# Run full pipeline
python scripts/run_pipeline.py \
    --input /path/to/dicom/study \
    --output /path/to/output \
    --annotations /path/to/train.csv \
    --device cuda

# Or run individual steps
python scripts/01_convert_dicom.py --input /path/to/dicom --output ./nifti
python scripts/02_preprocess_volume.py --input ./nifti/volume.nii.gz --output ./processed/preprocessed.nii.gz
python scripts/03_segment_vertebrae.py --input ./processed/preprocessed.nii.gz --output ./segmentation
python scripts/04_detect_fractures.py --input ./segmentation --annotations train.csv --output ./fractures
python scripts/05_generate_mesh.py --input ./segmentation --output ./meshes --fractures ./fractures/fracture_results.json
python scripts/06_train_gaussians.py --mesh ./meshes/cervical_spine.ply --output ./gsplat
python scripts/07_visualize_results.py --mesh ./meshes --gaussians ./gsplat/final_gaussians.ply --output ./visualization
```

## 📁 Project Structure

```
GaussianSplatting/
├── configs/                    # YAML configuration files
│   ├── preprocessing.yaml      # DICOM and volume settings
│   ├── segmentation.yaml       # TotalSegmentator settings
│   ├── mesh_generation.yaml    # Marching cubes settings
│   ├── gsplat_training.yaml    # Gaussian splatting training
│   └── visualization.yaml      # Visualization settings
├── src/                        # Source modules
│   ├── preprocessing/          # DICOM loading, HU windowing
│   ├── segmentation/           # TotalSegmentator wrapper
│   ├── fracture_detection/     # Fracture detection/localization
│   ├── mesh_generation/        # Marching cubes, mesh processing
│   ├── point_cloud/            # Point cloud generation
│   ├── gaussian_splatting/     # View generation, training
│   └── visualization/          # Volume, mesh, splat viewers
├── scripts/                    # Pipeline execution scripts
│   ├── 01_convert_dicom.py
│   ├── 02_preprocess_volume.py
│   ├── 03_segment_vertebrae.py
│   ├── 04_detect_fractures.py
│   ├── 05_generate_mesh.py
│   ├── 06_train_gaussians.py
│   ├── 07_visualize_results.py
│   └── run_pipeline.py         # Full pipeline runner
├── docs/                       # Documentation
│   └── PIPELINE.md             # Detailed pipeline docs
├── requirements.txt
├── setup.py
└── environment.yml
```

## 🔧 Configuration

### HU Windowing Presets

| Preset | Center | Width | Use Case |
|--------|--------|-------|----------|
| BONE | 400 | 1800 | Bone visualization |
| SOFT_TISSUE | 50 | 400 | Soft tissue |
| SPINE | 300 | 1500 | Balanced spine |

### Gaussian Splatting Parameters

```yaml
# configs/gsplat_training.yaml
training:
  num_iterations: 30000
  lr_position: 0.00016
  lr_feature: 0.0025
  lr_opacity: 0.05
  lr_scaling: 0.005
  lr_rotation: 0.001

densification:
  interval: 100
  start: 500
  stop: 15000
  grad_threshold: 0.0002
  min_opacity: 0.005
```

## 📊 Pipeline Stages

### 1. DICOM Conversion
Converts DICOM series to NIfTI format with proper metadata extraction.

### 2. Preprocessing
- **HU Windowing**: Bone window (W=1800, L=400)
- **Resampling**: 1mm isotropic voxels
- **Normalization**: Min-max to [0, 1]

### 3. Segmentation
Uses TotalSegmentator to segment C1-C7 vertebrae with high accuracy.

### 4. Fracture Detection
- Annotation-based detection using RSNA CSV labels
- Intensity-based detection using gradient analysis
- Generates fracture probability heatmaps

### 5. Mesh Generation
- Marching Cubes (Lewiner algorithm)
- Taubin smoothing (10 iterations)
- Quadric decimation (50% reduction)
- Color coding by vertebra and fracture status

### 6. Gaussian Splatting
- Orbital view generation (100 views)
- Point cloud initialization from mesh
- 30k iteration training with densification
- PLY export for visualization

### 7. Visualization
- Multi-slice volume viewer
- 3D mesh rendering with fracture highlighting
- Gaussian splat visualization
- Interactive combined display

## 📈 Performance

| Stage | Time (GPU) | Time (CPU) |
|-------|------------|------------|
| Preprocessing | ~30s | ~1m |
| Segmentation | ~2m | ~10m |
| Mesh Generation | ~10s | ~30s |
| View Generation | ~2m | ~5m |
| GSplat Training | ~20m | N/A |
| **Total** | **~25m** | **~17m** |

## 🔗 Dependencies

### Core Libraries
- `torch>=2.0` - Deep learning
- `gsplat>=1.0` - Gaussian Splatting
- `TotalSegmentator` - Medical segmentation
- `nibabel`, `pydicom` - Medical imaging
- `trimesh`, `open3d` - Mesh processing
- `pyvista` - 3D visualization

### Medical Imaging
- SimpleITK for resampling
- cc3d for connected components
- scipy.ndimage for morphological ops

## 📄 License

MIT License - See LICENSE file for details.

## 📚 References

- [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
- [RSNA 2022 Cervical Spine Fracture Detection](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection)
- [gsplat Library](https://docs.gsplat.studio/)

## 🤝 Contributing

Contributions welcome! Please read the contributing guidelines before submitting PRs.
