"""
OpenNeRF Trainer Module

Wraps nerfstudio's training pipeline to train OpenNeRF models from the
meshify3D pipeline's synthetic multi-view images.

OpenNeRF extends Nerfacto with:
  - A 3D feature field that maps points to CLIP/DINO features
  - Open-vocabulary querying for semantic scene understanding
  - Feature distillation from 2D foundation-model features

For medical cervical spine CT, this enables:
  - Learning volumetric appearance + semantic meaning simultaneously
  - Querying anatomical structures by text (e.g., "fracture", "C5 vertebra")
  - Dense 3D feature maps for downstream analysis

References:
  - https://docs.nerf.studio/nerfology/methods/opennerf.html
  - Engelmann et al., "OpenNeRF: Open Set 3D Neural Scene Segmentation
    with Pixel-Wise Features and Rendered Novel Views", 2024
"""

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


@dataclass
class NerfTrainingConfig:
    """
    Configuration for OpenNeRF / Nerfacto training via nerfstudio.

    Mirrors the structure of TrainingConfig for Gaussian Splatting so both
    methods can be configured and launched with the same workflow.
    """

    # ---- Method selection ------------------------------------------------
    # "nerfacto" for geometric-only, "opennerf" for semantic features
    method: str = "nerfacto"

    # ---- Iteration budget ------------------------------------------------
    max_num_iterations: int = 30000
    steps_per_save: int = 5000
    steps_per_eval_image: int = 500
    steps_per_eval_batch: int = 500

    # ---- Model architecture (Nerfacto) -----------------------------------
    num_proposal_samples_per_ray: Tuple[int, int] = (256, 96)
    num_nerf_samples_per_ray: int = 48
    proposal_update_every: int = 5
    proposal_warmup: int = 5000
    num_proposal_iterations: int = 2
    hidden_dim: int = 64
    hidden_dim_color: int = 64
    hidden_dim_transient: int = 64
    max_res: int = 2048
    log2_hashmap_size: int = 19
    proposal_net_args_list: Optional[List[Dict[str, Any]]] = None

    # ---- OpenNeRF feature field ------------------------------------------
    feature_dim: int = 512         # CLIP feature dimension
    feature_field_hidden_dim: int = 128
    feature_loss_weight: float = 0.01
    use_clip_features: bool = True
    use_dino_features: bool = False

    # ---- Learning rates --------------------------------------------------
    lr_init: float = 1e-2
    lr_final: float = 1e-4

    # ---- Data settings ---------------------------------------------------
    dataparser: str = "nerfstudio-data"
    downscale_factor: int = 1
    train_split_fraction: float = 0.9

    # ---- Loss / regularization -------------------------------------------
    distortion_loss_mult: float = 0.002
    interlevel_loss_mult: float = 1.0
    depth_loss_mult: float = 0.001
    orientation_loss_mult: float = 0.0001
    pred_normal_loss_mult: float = 0.001

    # ---- Hardware --------------------------------------------------------
    device: str = "cuda"
    mixed_precision: bool = True

    # ---- Logging ---------------------------------------------------------
    log_interval: int = 100
    viewer_enabled: bool = False  # headless by default for pipelines

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to flat dict for config injection."""
        result = {}
        for k, v in self.__dict__.items():
            if isinstance(v, tuple):
                result[k] = list(v)
            else:
                result[k] = v
        return result


class OpenNerfTrainer:
    """
    Trains OpenNeRF / Nerfacto models via nerfstudio.

    Two execution modes:
      1. **CLI mode** (default): Launches ``ns-train`` as a subprocess.
         Robust and uses nerfstudio's full pipeline including dataparsers,
         optimizers, schedulers, and checkpointing.
      2. **API mode**: Constructs nerfstudio config objects directly and
         calls ``trainer.train()`` in-process. Provides richer control but
         requires nerfstudio importable in the same Python environment.

    Attributes:
        config:     Training hyperparameters
        output_dir: Root directory for checkpoints, renders, and logs
    """

    def __init__(
        self,
        config: Optional[NerfTrainingConfig] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ):
        self.config = config or NerfTrainingConfig()
        self.output_dir = Path(output_dir) if output_dir else Path("./output/nerf")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Resolved after setup
        self._data_dir: Optional[Path] = None
        self._transforms_path: Optional[Path] = None
        self._experiment_name: str = "cervical_spine_nerf"

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup_from_transforms(
        self,
        transforms_path: Union[str, Path],
        images_dir: Optional[Union[str, Path]] = None,
        experiment_name: str = "cervical_spine_nerf",
    ) -> None:
        """
        Configure training from an existing nerfstudio transforms.json.

        If the transforms.json was already written by NerfDatasetAdapter,
        images_dir can be left as ``None`` (inferred from file_path entries).

        Args:
            transforms_path: Path to transforms.json (nerfstudio format)
            images_dir: Optional override for image directory
            experiment_name: Name for the experiment / run
        """
        self._transforms_path = Path(transforms_path)
        self._data_dir = self._transforms_path.parent
        self._experiment_name = experiment_name

        if images_dir is not None:
            self._images_dir = Path(images_dir)
        else:
            self._images_dir = self._data_dir / "images"

        # Validate
        if not self._transforms_path.exists():
            raise FileNotFoundError(
                f"transforms.json not found: {self._transforms_path}"
            )
        if not self._images_dir.exists():
            raise FileNotFoundError(
                f"Images directory not found: {self._images_dir}"
            )

        n_images = len(list(self._images_dir.glob("*.png")))
        print(f"OpenNeRF setup:")
        print(f"  Method:     {self.config.method}")
        print(f"  Data:       {self._data_dir}")
        print(f"  Images:     {n_images}")
        print(f"  Iterations: {self.config.max_num_iterations}")
        print(f"  Output:     {self.output_dir}")

    def setup_from_pipeline(
        self,
        cameras: List,
        images: List[np.ndarray],
        experiment_name: str = "cervical_spine_nerf",
    ) -> None:
        """
        Configure training directly from pipeline cameras and images.

        Internally creates a nerfstudio-format dataset via NerfDatasetAdapter.

        Args:
            cameras: List of CameraParameters from view_generator
            images:  List of rendered images (H, W, 3) uint8
            experiment_name: Name for the experiment / run
        """
        from .nerfstudio_adapter import NerfDatasetAdapter

        adapter = NerfDatasetAdapter(self.output_dir / "dataset")
        transforms_path = adapter.from_pipeline_cameras(cameras, images)

        self.setup_from_transforms(
            transforms_path,
            experiment_name=experiment_name,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self) -> Dict[str, Any]:
        """
        Run training. Tries API mode first, falls back to CLI.

        Returns:
            Dict with training results:
                - method: str
                - output_dir: str
                - checkpoint_dir: str
                - total_time: float (seconds)
                - final_step: int
        """
        if self._data_dir is None:
            raise RuntimeError("Call setup_from_transforms() or setup_from_pipeline() first.")

        start = time.time()

        try:
            result = self._train_api()
            result["mode"] = "api"
        except (ImportError, Exception) as exc:
            print(f"API training unavailable ({exc}), falling back to CLI...")
            result = self._train_cli()
            result["mode"] = "cli"

        result["total_time"] = time.time() - start
        result["method"] = self.config.method

        # Persist results
        with open(self.output_dir / "training_results.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        self._print_summary(result)
        return result

    # ------------------------------------------------------------------
    # API-based training (in-process)
    # ------------------------------------------------------------------

    def _train_api(self) -> Dict[str, Any]:
        """
        Train using nerfstudio Python API directly.

        Constructs the full config → pipeline → trainer stack in-process.
        """
        # ---- nerfstudio imports (will raise ImportError if missing) ----
        from nerfstudio.configs.method_configs import method_configs
        from nerfstudio.engine.trainer import TrainerConfig
        from nerfstudio.engine.optimizers import AdamOptimizerConfig
        from nerfstudio.engine.schedulers import CosineDecaySchedulerConfig
        from nerfstudio.data.datamanagers.full_images_datamanager import (
            FullImageDatamanagerConfig,
        )
        from nerfstudio.data.dataparsers.nerfstudio_dataparser import (
            NerfstudioDataParserConfig,
        )

        # ---- Resolve method config ------------------------------------
        method_name = self.config.method
        if method_name in method_configs:
            cfg = method_configs[method_name].copy()
        else:
            # Default to nerfacto if method key not found
            print(f"Method '{method_name}' not in nerfstudio registry, using nerfacto")
            cfg = method_configs["nerfacto"].copy()

        # ---- Override data settings -----------------------------------
        cfg.data = self._data_dir
        cfg.output_dir = self.output_dir
        cfg.experiment_name = self._experiment_name
        cfg.max_num_iterations = self.config.max_num_iterations
        cfg.steps_per_save = self.config.steps_per_save
        cfg.steps_per_eval_image = self.config.steps_per_eval_image
        cfg.steps_per_eval_batch = self.config.steps_per_eval_batch
        cfg.mixed_precision = self.config.mixed_precision
        cfg.vis = "viewer" if self.config.viewer_enabled else "tensorboard"

        # ---- Override dataparser config --------------------------------
        if hasattr(cfg, "pipeline") and hasattr(cfg.pipeline, "datamanager"):
            dm_cfg = cfg.pipeline.datamanager
            if hasattr(dm_cfg, "dataparser"):
                dm_cfg.dataparser = NerfstudioDataParserConfig(
                    data=self._data_dir,
                    downscale_factor=self.config.downscale_factor,
                    train_split_fraction=self.config.train_split_fraction,
                )

        # ---- Override model hyperparameters ----------------------------
        if hasattr(cfg, "pipeline") and hasattr(cfg.pipeline, "model"):
            model_cfg = cfg.pipeline.model
            for attr in [
                "num_nerf_samples_per_ray",
                "hidden_dim",
                "hidden_dim_color",
                "hidden_dim_transient",
                "max_res",
                "log2_hashmap_size",
                "distortion_loss_mult",
                "interlevel_loss_mult",
                "orientation_loss_mult",
                "pred_normal_loss_mult",
            ]:
                if hasattr(model_cfg, attr) and hasattr(self.config, attr):
                    setattr(model_cfg, attr, getattr(self.config, attr))

        # ---- Override optimizer ----------------------------------------
        if hasattr(cfg, "optimizers"):
            for opt_name in cfg.optimizers:
                opt_cfg = cfg.optimizers[opt_name]
                if hasattr(opt_cfg, "optimizer"):
                    opt_cfg.optimizer.lr = self.config.lr_init
                if hasattr(opt_cfg, "scheduler"):
                    if hasattr(opt_cfg.scheduler, "max_steps"):
                        opt_cfg.scheduler.max_steps = self.config.max_num_iterations

        # ---- Build and launch trainer ----------------------------------
        cfg.set_timestamp()
        trainer = cfg.setup()
        trainer.setup()
        trainer.train()

        # ---- Gather results -------------------------------------------
        checkpoint_dir = self._find_checkpoint_dir()
        return {
            "output_dir": str(self.output_dir),
            "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else "",
            "final_step": self.config.max_num_iterations,
        }

    # ------------------------------------------------------------------
    # CLI-based training (subprocess)
    # ------------------------------------------------------------------

    def _train_cli(self) -> Dict[str, Any]:
        """
        Train by launching ``ns-train`` as a subprocess.

        This is the most reliable mode — it isolates nerfstudio's
        environment and doesn't require importing nerfstudio in the
        current process.
        """
        cmd = self._build_cli_command()

        print(f"\nLaunching nerfstudio training...")
        print(f"  Command: {' '.join(cmd[:6])} ...")

        log_path = self.output_dir / "ns_train.log"

        with open(log_path, "w") as log_file:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(self.output_dir),
            )

            step = 0
            for line in process.stdout:
                log_file.write(line)
                log_file.flush()

                # Parse step progress from nerfstudio output
                if "step:" in line.lower() or "train/" in line.lower():
                    try:
                        parts = line.strip().split()
                        for part in parts:
                            if part.isdigit():
                                candidate = int(part)
                                if candidate > step:
                                    step = candidate
                                    break
                    except (ValueError, IndexError):
                        pass

                    if step > 0 and step % self.config.log_interval == 0:
                        pct = 100 * step / self.config.max_num_iterations
                        print(f"  Step {step:>6d}/{self.config.max_num_iterations} ({pct:.1f}%)")

            process.wait()

        if process.returncode != 0:
            print(f"  ns-train exited with code {process.returncode}")
            print(f"  See log: {log_path}")
            raise RuntimeError(
                f"ns-train failed (exit code {process.returncode}). "
                f"Check {log_path} for details."
            )

        checkpoint_dir = self._find_checkpoint_dir()
        return {
            "output_dir": str(self.output_dir),
            "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else "",
            "final_step": step or self.config.max_num_iterations,
            "log_path": str(log_path),
        }

    def _build_cli_command(self) -> List[str]:
        """Construct the ns-train CLI command with all relevant flags."""
        cmd = [
            "ns-train",
            self.config.method,
            "--data", str(self._data_dir),
            "--output-dir", str(self.output_dir),
            "--experiment-name", self._experiment_name,
            "--max-num-iterations", str(self.config.max_num_iterations),
            "--steps-per-save", str(self.config.steps_per_save),
            "--steps-per-eval-image", str(self.config.steps_per_eval_image),
            "--steps-per-eval-batch", str(self.config.steps_per_eval_batch),
            "--pipeline.model.num-nerf-samples-per-ray",
            str(self.config.num_nerf_samples_per_ray),
            "--pipeline.model.hidden-dim", str(self.config.hidden_dim),
            "--pipeline.model.hidden-dim-color", str(self.config.hidden_dim_color),
            "--pipeline.model.max-res", str(self.config.max_res),
            "--pipeline.model.log2-hashmap-size", str(self.config.log2_hashmap_size),
        ]

        # Disable viewer for headless training
        if not self.config.viewer_enabled:
            cmd.extend(["--vis", "tensorboard"])

        # Mixed precision
        if self.config.mixed_precision:
            cmd.extend(["--mixed-precision", "True"])

        # Dataparser overrides
        cmd.extend([
            "nerfstudio-data",
            "--downscale-factor", str(self.config.downscale_factor),
            "--train-split-fraction", str(self.config.train_split_fraction),
        ])

        return cmd

    # ------------------------------------------------------------------
    # Checkpoint management
    # ------------------------------------------------------------------

    def _find_checkpoint_dir(self) -> Optional[Path]:
        """
        Locate the latest nerfstudio checkpoint directory.

        nerfstudio writes to:
            output_dir / experiment_name / method / timestamp / nerfstudio_models/
        """
        # Search common patterns
        search_roots = [
            self.output_dir,
            self.output_dir / self._experiment_name,
        ]

        for root in search_roots:
            if not root.exists():
                continue
            for ckpt in sorted(root.rglob("step-*.ckpt"), reverse=True):
                return ckpt.parent

            # Also check nerfstudio_models dir
            for model_dir in root.rglob("nerfstudio_models"):
                if model_dir.is_dir():
                    return model_dir

        return None

    def get_latest_checkpoint(self) -> Optional[Path]:
        """Return path to the latest checkpoint file."""
        ckpt_dir = self._find_checkpoint_dir()
        if ckpt_dir is None:
            return None

        ckpts = sorted(ckpt_dir.glob("step-*.ckpt"), reverse=True)
        return ckpts[0] if ckpts else None

    def export_pointcloud(
        self,
        output_path: Optional[Union[str, Path]] = None,
        num_points: int = 1_000_000,
    ) -> Path:
        """
        Export a point cloud from the trained NeRF.

        Uses nerfstudio's ``ns-export`` command to extract a dense
        point cloud, which can then feed into the rest of the
        meshify3D pipeline (mesh generation, visualization, etc.).

        Args:
            output_path: Output PLY path (default: output_dir/pointcloud.ply)
            num_points:  Number of points to sample

        Returns:
            Path to the exported PLY
        """
        if output_path is None:
            output_path = self.output_dir / "pointcloud.ply"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        config_path = self._find_config_yml()
        if config_path is None:
            raise FileNotFoundError(
                "No nerfstudio config.yml found. Train a model first."
            )

        cmd = [
            "ns-export", "pointcloud",
            "--load-config", str(config_path),
            "--output-dir", str(output_path.parent),
            "--num-points", str(num_points),
            "--remove-outliers", "True",
            "--normal-method", "open3d",
        ]

        print(f"Exporting point cloud ({num_points:,} points)...")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"ns-export failed: {result.stderr}")

        # nerfstudio writes to output_dir/point_cloud.ply
        ns_output = output_path.parent / "point_cloud.ply"
        if ns_output.exists() and ns_output != output_path:
            ns_output.rename(output_path)

        print(f"Point cloud exported → {output_path}")
        return output_path

    def export_mesh(
        self,
        output_path: Optional[Union[str, Path]] = None,
        resolution: int = 256,
    ) -> Path:
        """
        Export a mesh from the trained NeRF via marching cubes.

        Args:
            output_path: Output mesh path (default: output_dir/mesh.ply)
            resolution: Marching cubes grid resolution

        Returns:
            Path to the exported mesh
        """
        if output_path is None:
            output_path = self.output_dir / "nerf_mesh.ply"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        config_path = self._find_config_yml()
        if config_path is None:
            raise FileNotFoundError(
                "No nerfstudio config.yml found. Train a model first."
            )

        cmd = [
            "ns-export", "marching-cubes-mesh",
            "--load-config", str(config_path),
            "--output-dir", str(output_path.parent),
            "--resolution", str(resolution),
        ]

        print(f"Exporting mesh (resolution={resolution})...")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"ns-export mesh failed: {result.stderr}")

        print(f"Mesh exported → {output_path}")
        return output_path

    def _find_config_yml(self) -> Optional[Path]:
        """Locate the nerfstudio config.yml for a trained model."""
        for config in sorted(self.output_dir.rglob("config.yml"), reverse=True):
            return config
        return None

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _print_summary(self, result: Dict[str, Any]) -> None:
        """Print post-training summary."""
        print("\n" + "=" * 60)
        print("  OpenNeRF Training Complete")
        print("=" * 60)
        print(f"  Method:      {result.get('method', 'unknown')}")
        print(f"  Mode:        {result.get('mode', 'unknown')}")
        print(f"  Final step:  {result.get('final_step', '?')}")
        print(f"  Time:        {result.get('total_time', 0)/60:.1f} min")
        print(f"  Output:      {result.get('output_dir', '?')}")
        ckpt = result.get("checkpoint_dir", "")
        if ckpt:
            print(f"  Checkpoint:  {ckpt}")
        print("=" * 60)


# ======================================================================
# Convenience function (mirrors train_gaussians)
# ======================================================================


def train_nerf(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    method: str = "nerfacto",
    max_iterations: int = 30000,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Convenience function for one-call NeRF training.

    Equivalent to constructing OpenNerfTrainer + config manually.

    Args:
        data_dir:       Directory containing transforms.json + images/
        output_dir:     Where to write checkpoints
        method:         "nerfacto" or "opennerf"
        max_iterations: Training budget
        device:         "cuda" or "cpu"

    Returns:
        Training results dict
    """
    config = NerfTrainingConfig(
        method=method,
        max_num_iterations=max_iterations,
        device=device,
    )
    trainer = OpenNerfTrainer(config, output_dir=output_dir)
    trainer.setup_from_transforms(
        transforms_path=Path(data_dir) / "transforms.json",
        images_dir=Path(data_dir) / "images",
    )
    return trainer.train()


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3:
        data = sys.argv[1]
        out = sys.argv[2]
        method = sys.argv[3] if len(sys.argv) > 3 else "nerfacto"
        iters = int(sys.argv[4]) if len(sys.argv) > 4 else 30000

        print(f"Training {method} on {data} → {out}")
        results = train_nerf(data, out, method=method, max_iterations=iters)
        print(f"Done in {results['total_time']/60:.1f} min")
    else:
        print("Usage: python opennerf_trainer.py <data_dir> <output_dir> [method] [iterations]")
