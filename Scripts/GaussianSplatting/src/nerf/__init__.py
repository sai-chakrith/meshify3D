"""
NeRF / OpenNeRF Module

Provides Neural Radiance Field training and rendering as an alternative
to Gaussian Splatting for 3D cervical spine CT visualization.

Built on nerfstudio's OpenNeRF method, which extends Nerfacto with
open-vocabulary 3D feature field learning for semantic understanding.

Classes:
    NerfDatasetAdapter  - Converts pipeline data to nerfstudio format
    OpenNerfTrainer     - Trains OpenNeRF models via nerfstudio
    NerfTrainingConfig  - Configuration dataclass for NeRF training
    NerfRenderer        - Renders trained NeRF models from arbitrary viewpoints

Usage:
    from src.nerf import OpenNerfTrainer, NerfTrainingConfig, NerfRenderer

    # Train
    config = NerfTrainingConfig(max_num_iterations=30000)
    trainer = OpenNerfTrainer(config, output_dir="output/nerf")
    trainer.setup_from_transforms("path/to/transforms.json", "path/to/images")
    results = trainer.train()

    # Render
    renderer = NerfRenderer()
    renderer.load_model("output/nerf")
    image = renderer.render(camera_params)
"""

from .nerfstudio_adapter import NerfDatasetAdapter
from .opennerf_trainer import OpenNerfTrainer, NerfTrainingConfig, train_nerf
from .nerf_renderer import NerfRenderer, render_nerf_view, render_nerf_video

__all__ = [
    "NerfDatasetAdapter",
    "OpenNerfTrainer",
    "NerfTrainingConfig",
    "train_nerf",
    "NerfRenderer",
    "render_nerf_view",
    "render_nerf_video",
]
