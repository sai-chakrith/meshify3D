# Contributing to Meshify 3D

Thank you for your interest in contributing! This document covers code style, branch workflow, and how to submit changes.

---

## Table of Contents

1. [Getting Started](#getting-started)
2. [Project Structure](#project-structure)
3. [Code Style](#code-style)
4. [Branch Strategy](#branch-strategy)
5. [Pull Request Process](#pull-request-process)
6. [Adding a New Pipeline Stage](#adding-a-new-pipeline-stage)
7. [Adding a New 3D Backend](#adding-a-new-3d-backend)
8. [Testing](#testing)

---

## Getting Started

```bash
# Fork and clone
git clone https://github.com/<you>/meshify3D.git
cd meshify3D

# Create virtual environment
python -m venv .venv && source .venv/bin/activate

# Install in editable mode
pip install -r requirements.txt
pip install -r Scripts/GaussianSplatting/requirements.txt
pip install -e Scripts/GaussianSplatting
```

---

## Project Structure

```
Scripts/GaussianSplatting/
├── configs/          ← YAML configuration files
├── docs/             ← Documentation (you are here)
├── scripts/          ← Standalone entry-point scripts (01–07)
└── src/              ← Importable library code
    ├── preprocessing/
    ├── segmentation/
    ├── fracture_detection/
    ├── mesh_generation/
    ├── point_cloud/
    ├── gaussian_splatting/
    ├── nerf/
    └── visualization/
```

**Key rule:** `scripts/` files call into `src/` modules. Business logic lives in `src/`.

---

## Code Style

### Python

- **Formatter:** `black` (line length 100)
- **Linter:** `ruff` (replaces flake8 + isort)
- **Type hints:** Required on all public functions
- **Docstrings:** Google-style

```python
def resample_volume(
    volume: np.ndarray,
    original_spacing: tuple[float, float, float],
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    order: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a 3D volume to target voxel spacing.

    Args:
        volume: Input 3D array (D, H, W).
        original_spacing: Current voxel size in mm.
        target_spacing: Desired voxel size in mm.
        order: Spline interpolation order.

    Returns:
        Tuple of (resampled_volume, affine_matrix).

    Raises:
        ValueError: If volume is not 3-dimensional.
    """
```

### YAML Configs

- 2-space indentation
- Comments on every non-obvious key
- Group related keys under descriptive headings

### Commits

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(nerf): add OpenNeRF semantic feature query
fix(mesh): handle zero-face meshes in decimation
docs: add CONFIGURATION.md reference
refactor(preprocessing): extract HU windowing presets
```

---

## Branch Strategy

```
main          ← stable, deployable
  ├── develop ← integration branch
  │   ├── feat/nerf-opennerf
  │   ├── fix/mesh-decimation
  │   └── docs/configuration-ref
```

| Branch | Purpose | Merges Into |
|--------|---------|-------------|
| `main` | Production-ready code | — |
| `develop` | Integration & testing | `main` (via release PR) |
| `feat/<name>` | New feature | `develop` |
| `fix/<name>` | Bug fix | `develop` |
| `docs/<name>` | Documentation only | `develop` |
| `refactor/<name>` | Code restructure | `develop` |

---

## Pull Request Process

1. **Create a feature branch** from `develop`.
2. **Make your changes**. Keep commits atomic.
3. **Self-review:** run `black`, `ruff`, and tests locally.
4. **Open a PR** against `develop` with:
   - Clear title following conventional commits
   - Description of *what* and *why*
   - Screenshots / output snippets if visual
   - Link to related issue (if any)
5. **At least one approval** required before merge.
6. **Squash-merge** to keep history clean.

### PR Checklist

- [ ] Code follows the style guide
- [ ] Type hints added on public functions
- [ ] Docstrings added / updated
- [ ] YAML config updated (if new parameters)
- [ ] Documentation updated (if user-facing change)
- [ ] No new linter warnings

---

## Adding a New Pipeline Stage

1. **Create a module** under `src/<stage_name>/`:
   ```
   src/my_stage/
   ├── __init__.py
   └── my_processor.py
   ```
2. **Export** the public class/functions from `__init__.py`.
3. **Register** the module in `src/__init__.py`.
4. **Create a script** `scripts/0X_my_stage.py` with `main()` and `argparse`.
5. **Add a step** in `scripts/run_pipeline.py` (in the `STEPS` list).
6. **Add a YAML config** `configs/my_stage.yaml`.
7. **Document** in `docs/API_REFERENCE.md` and `docs/PIPELINE.md`.

---

## Adding a New 3D Backend

Follow the pattern set by `gaussian_splatting/` and `nerf/`:

1. Create `src/<backend>/` with:
   - `__init__.py` — exports
   - `trainer.py` — training logic (implement `train()`, `export_*()`)
   - `renderer.py` — rendering (implement `render()`, `render_orbit()`)
2. Add a training config YAML in `configs/`.
3. Add a standalone script `scripts/06c_train_<backend>.py`.
4. Register the `--method` option in `run_pipeline.py`.
5. Update `docs/` with a dedicated `<BACKEND>_INTEGRATION.md`.

The trainer should accept:
- A `transforms.json` (nerfstudio format) **or** mesh + view images
- A config dataclass with sensible defaults
- `train()` → model checkpoint
- `export_pointcloud()` → PLY
- `export_mesh()` → PLY / OBJ

The renderer should accept:
- A model path
- Camera pose (4×4 matrix)
- `render()` → RGB numpy array
- `render_orbit()` → list of frames

---

## Testing

Tests live in a `tests/` directory (create if missing):

```bash
# Run all tests
python -m pytest tests/ -v

# Run a specific module's tests
python -m pytest tests/test_preprocessing.py -v

# With coverage
python -m pytest tests/ --cov=src --cov-report=term-missing
```

### Writing Tests

```python
import numpy as np
import pytest
from src.preprocessing import HUWindowing

def test_bone_window():
    windowing = HUWindowing(preset="BONE")
    volume = np.array([-1000, 0, 400, 2000], dtype=np.float32)
    result = windowing.apply(volume)
    assert result.min() >= 0.0
    assert result.max() <= 1.0
```

---

## Questions?

Open an issue or reach out to the maintainers. We're happy to help!
