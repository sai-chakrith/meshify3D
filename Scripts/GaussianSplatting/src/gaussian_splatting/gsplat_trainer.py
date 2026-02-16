"""
Gaussian Splatting Trainer Module

Handles training of 3D Gaussian Splatting models.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import time

import numpy as np


@dataclass
class TrainingConfig:
    """Configuration for Gaussian Splatting training."""
    # Training parameters
    num_iterations: int = 30000
    batch_size: int = 1
    
    # Learning rates
    lr_position: float = 0.00016
    lr_scale: float = 0.005
    lr_rotation: float = 0.001
    lr_opacity: float = 0.05
    lr_features: float = 0.0025
    lr_features_rest: float = 0.0025 / 20
    
    # Learning rate schedule
    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    position_lr_delay_mult: float = 0.01
    position_lr_max_steps: int = 30000
    
    # Densification
    densify_from_iter: int = 500
    densify_until_iter: int = 15000
    densify_grad_threshold: float = 0.0002
    densification_interval: int = 100
    opacity_reset_interval: int = 3000
    
    # Pruning
    percent_dense: float = 0.01
    min_opacity: float = 0.005
    max_screen_size: int = 20
    
    # Loss weights
    lambda_dssim: float = 0.2
    
    # Spherical harmonics
    sh_degree: int = 3
    sh_upgrade_interval: int = 1000
    
    # Output
    save_interval: int = 7000
    log_interval: int = 100
    
    # Device
    device: str = "cuda"
    
    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items()}


class GaussianSplattingTrainer:
    """
    Trainer for 3D Gaussian Splatting.
    
    Implements the training loop for optimizing Gaussian parameters
    from multi-view images.
    
    Attributes:
        config: Training configuration
        output_dir: Directory for outputs
        device: Torch device
    """
    
    def __init__(
        self,
        config: Optional[TrainingConfig] = None,
        output_dir: Optional[Union[str, Path]] = None
    ):
        self.config = config or TrainingConfig()
        self.output_dir = Path(output_dir) if output_dir else Path("./output")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.iteration = 0
        self.losses = []
        
    def setup(self, initial_params, images: List[np.ndarray], cameras: List):
        """
        Set up training with initial parameters and data.
        
        Args:
            initial_params: GaussianParameters from initialization
            images: List of ground truth images
            cameras: List of CameraParameters
        """
        import torch
        
        self.device = torch.device(self.config.device)
        
        # Store data
        self.gt_images = [
            torch.from_numpy(img).float().to(self.device) / 255.0
            for img in images
        ]
        self.cameras = cameras
        
        # Initialize Gaussian model
        self._init_model(initial_params)
        
        # Initialize optimizer
        self._init_optimizer()
        
        print(f"Training setup complete:")
        print(f"  Gaussians: {len(self.means)}")
        print(f"  Images: {len(images)}")
        print(f"  Device: {self.device}")
    
    def _init_model(self, params):
        """Initialize Gaussian model from parameters."""
        import torch
        
        # Convert parameters to torch tensors
        self.means = torch.nn.Parameter(
            torch.from_numpy(params.positions).float().to(self.device)
        )
        self.scales = torch.nn.Parameter(
            torch.from_numpy(params.scales).float().to(self.device)
        )
        self.rotations = torch.nn.Parameter(
            torch.from_numpy(params.rotations).float().to(self.device)
        )
        self.opacities = torch.nn.Parameter(
            torch.from_numpy(params.opacities).float().to(self.device)
        )
        self.features_dc = torch.nn.Parameter(
            torch.from_numpy(params.features_dc).float().to(self.device)
        )
        self.features_rest = torch.nn.Parameter(
            torch.from_numpy(params.features_rest).float().to(self.device)
        )
        
        # Densification accumulators
        self.max_2d_size = torch.zeros(len(self.means), device=self.device)
        self.xyz_gradient_accum = torch.zeros(len(self.means), device=self.device)
        self.denom = torch.zeros(len(self.means), device=self.device)
        
    def _init_optimizer(self):
        """Initialize optimizer with per-parameter learning rates."""
        import torch
        
        self.optimizer = torch.optim.Adam([
            {'params': [self.means], 'lr': self.config.lr_position},
            {'params': [self.scales], 'lr': self.config.lr_scale},
            {'params': [self.rotations], 'lr': self.config.lr_rotation},
            {'params': [self.opacities], 'lr': self.config.lr_opacity},
            {'params': [self.features_dc], 'lr': self.config.lr_features},
            {'params': [self.features_rest], 'lr': self.config.lr_features_rest},
        ], lr=0.0)
    
    def train(self) -> Dict[str, float]:
        """
        Run training loop.
        
        Returns:
            Dictionary with training metrics
        """
        import torch
        from torch.nn import functional as F
        
        print(f"\nStarting training for {self.config.num_iterations} iterations...")
        start_time = time.time()
        
        for iteration in range(self.iteration, self.config.num_iterations):
            self.iteration = iteration
            
            # Update learning rate
            self._update_learning_rate()
            
            # Random view selection
            view_idx = np.random.randint(len(self.gt_images))
            gt_image = self.gt_images[view_idx]
            camera = self.cameras[view_idx]
            
            # Render
            rendered = self._render(camera)
            
            # Compute loss
            loss = self._compute_loss(rendered, gt_image)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Densification and pruning
            if iteration < self.config.densify_until_iter:
                self._accumulate_gradients()
                
                if iteration >= self.config.densify_from_iter:
                    if iteration % self.config.densification_interval == 0:
                        self._densify_and_prune()
                    
                    if iteration % self.config.opacity_reset_interval == 0:
                        self._reset_opacity()
            
            # Optimizer step
            self.optimizer.step()
            
            # Logging
            self.losses.append(loss.item())
            
            if iteration % self.config.log_interval == 0:
                avg_loss = np.mean(self.losses[-100:])
                elapsed = time.time() - start_time
                print(f"Iter {iteration:6d} | Loss: {avg_loss:.6f} | "
                      f"Gaussians: {len(self.means):,} | "
                      f"Time: {elapsed/60:.1f}min")
            
            # Save checkpoint
            if iteration % self.config.save_interval == 0 and iteration > 0:
                self._save_checkpoint(iteration)
        
        # Final save
        self._save_checkpoint(self.config.num_iterations)
        
        total_time = time.time() - start_time
        print(f"\nTraining complete in {total_time/60:.1f} minutes")
        print(f"Final Gaussians: {len(self.means):,}")
        
        return {
            'final_loss': self.losses[-1],
            'num_gaussians': len(self.means),
            'training_time': total_time,
        }
    
    def _render(self, camera) -> 'torch.Tensor':
        """
        Render Gaussians from camera viewpoint.
        
        This is a simplified rendering implementation.
        For production use, integrate with gsplat library.
        """
        import torch
        
        try:
            # Try to use gsplat for rendering
            from gsplat import rasterization
            
            # Get camera matrices
            viewmat = torch.from_numpy(camera.get_view_matrix()).float().to(self.device)
            projmat = torch.from_numpy(camera.get_projection_matrix()).float().to(self.device)
            K = torch.from_numpy(camera.get_intrinsics()).float().to(self.device)
            
            # Prepare Gaussian parameters
            means3d = self.means
            scales = torch.exp(self.scales)
            quats = F.normalize(self.rotations, dim=-1)
            opacities = torch.sigmoid(self.opacities)
            
            # Colors from SH
            C0 = 0.28209479177387814
            colors = self.features_dc * C0
            colors = torch.sigmoid(colors)
            
            # Rasterize
            rendered, _, _ = rasterization(
                means=means3d,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmat.unsqueeze(0),
                Ks=K.unsqueeze(0),
                width=camera.width,
                height=camera.height,
                near_plane=camera.near,
                far_plane=camera.far,
            )
            
            return rendered.squeeze(0).permute(1, 2, 0)  # (H, W, 3)
            
        except ImportError:
            # Fallback: simple point rendering
            return self._render_simple(camera)
    
    def _render_simple(self, camera) -> 'torch.Tensor':
        """Simple fallback rendering by projecting points."""
        import torch
        
        # Project points to screen
        viewmat = torch.from_numpy(camera.get_view_matrix()).float().to(self.device)
        K = torch.from_numpy(camera.get_intrinsics()).float().to(self.device)
        
        # Transform to camera space
        points_homo = torch.cat([
            self.means,
            torch.ones(len(self.means), 1, device=self.device)
        ], dim=-1)
        
        cam_points = points_homo @ torch.inverse(viewmat).T
        cam_points = cam_points[:, :3]
        
        # Project to image
        proj = cam_points @ K.T
        uv = proj[:, :2] / (proj[:, 2:3] + 1e-6)
        
        # Rasterize (simple accumulation)
        H, W = camera.height, camera.width
        image = torch.zeros(H, W, 3, device=self.device)
        
        # Get colors
        C0 = 0.28209479177387814
        colors = torch.sigmoid(self.features_dc * C0)
        opacities = torch.sigmoid(self.opacities)
        
        # Simple splatting
        u = uv[:, 0].long()
        v = uv[:, 1].long()
        valid = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (cam_points[:, 2] > 0)
        
        for i in range(len(u)):
            if valid[i]:
                image[v[i], u[i]] += colors[i] * opacities[i]
        
        image = torch.clamp(image, 0, 1)
        
        return image
    
    def _compute_loss(self, rendered, gt) -> 'torch.Tensor':
        """Compute training loss."""
        import torch
        from torch.nn import functional as F
        
        # L1 loss
        l1_loss = F.l1_loss(rendered, gt)
        
        # SSIM loss (simplified)
        ssim_loss = 1 - self._compute_ssim(rendered, gt)
        
        # Combined loss
        loss = (1 - self.config.lambda_dssim) * l1_loss + \
               self.config.lambda_dssim * ssim_loss
        
        return loss
    
    def _compute_ssim(self, img1, img2, window_size: int = 11) -> 'torch.Tensor':
        """Compute SSIM between two images."""
        import torch
        from torch.nn import functional as F
        
        # Reshape for convolution
        img1 = img1.permute(2, 0, 1).unsqueeze(0)
        img2 = img2.permute(2, 0, 1).unsqueeze(0)
        
        # Create Gaussian window
        sigma = 1.5
        gauss = torch.Tensor([
            np.exp(-(x - window_size//2)**2 / (2*sigma**2))
            for x in range(window_size)
        ]).to(img1.device)
        gauss = gauss / gauss.sum()
        window = gauss.unsqueeze(1) @ gauss.unsqueeze(0)
        window = window.expand(3, 1, window_size, window_size)
        
        # Compute SSIM
        mu1 = F.conv2d(img1, window, padding=window_size//2, groups=3)
        mu2 = F.conv2d(img2, window, padding=window_size//2, groups=3)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu12 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=3) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size//2, groups=3) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=3) - mu12
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim = ((2*mu12 + C1) * (2*sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return ssim.mean()
    
    def _update_learning_rate(self):
        """Update learning rate with schedule."""
        import torch
        
        t = self.iteration / self.config.position_lr_max_steps
        lr = self.config.position_lr_final + \
             (self.config.position_lr_init - self.config.position_lr_final) * \
             max(0, np.cos(np.pi * t) * 0.5 + 0.5)
        
        for param_group in self.optimizer.param_groups:
            if param_group['params'][0] is self.means:
                param_group['lr'] = lr
    
    def _accumulate_gradients(self):
        """Accumulate gradients for densification."""
        import torch
        
        if self.means.grad is not None:
            grad_norm = self.means.grad.norm(dim=-1)
            self.xyz_gradient_accum += grad_norm
            self.denom += 1
    
    def _densify_and_prune(self):
        """Densify and prune Gaussians."""
        import torch
        
        # Compute gradient threshold mask
        grads = self.xyz_gradient_accum / (self.denom + 1e-10)
        grads[grads.isnan()] = 0
        
        # Clone Gaussians with high gradients and large scale
        clone_mask = grads >= self.config.densify_grad_threshold
        scales_exp = torch.exp(self.scales)
        clone_mask &= scales_exp.max(dim=-1).values <= self.config.percent_dense * 1000
        
        if clone_mask.sum() > 0:
            self._clone_gaussians(clone_mask)
        
        # Split Gaussians with high gradients and small scale
        split_mask = grads >= self.config.densify_grad_threshold
        split_mask &= scales_exp.max(dim=-1).values > self.config.percent_dense * 1000
        
        if split_mask.sum() > 0:
            self._split_gaussians(split_mask)
        
        # Prune low-opacity Gaussians
        opacities = torch.sigmoid(self.opacities)
        prune_mask = opacities < self.config.min_opacity
        
        if prune_mask.sum() > 0:
            self._prune_gaussians(prune_mask)
        
        # Reset accumulators
        self.xyz_gradient_accum.zero_()
        self.denom.zero_()
    
    def _clone_gaussians(self, mask):
        """Clone selected Gaussians."""
        import torch
        
        new_means = self.means.data[mask]
        new_scales = self.scales.data[mask]
        new_rotations = self.rotations.data[mask]
        new_opacities = self.opacities.data[mask]
        new_features_dc = self.features_dc.data[mask]
        new_features_rest = self.features_rest.data[mask]
        
        self._extend_gaussians(
            new_means, new_scales, new_rotations,
            new_opacities, new_features_dc, new_features_rest
        )
    
    def _split_gaussians(self, mask):
        """Split selected Gaussians."""
        import torch
        
        n_split = mask.sum().item()
        
        # Get parameters to split
        means = self.means.data[mask]
        scales = torch.exp(self.scales.data[mask])
        rotations = self.rotations.data[mask]
        opacities = self.opacities.data[mask]
        features_dc = self.features_dc.data[mask]
        features_rest = self.features_rest.data[mask]
        
        # Generate offsets
        stds = scales
        samples = torch.randn(n_split, 3, device=self.device) * stds
        
        # New positions
        new_means = means + samples
        
        # Reduce scale
        new_scales = torch.log(scales / 1.6)
        
        # Create new Gaussians
        self._extend_gaussians(
            new_means, new_scales, rotations.clone(),
            opacities.clone(), features_dc.clone(), features_rest.clone()
        )
        
        # Also reduce scale of original
        with torch.no_grad():
            self.scales.data[mask] = new_scales
    
    def _prune_gaussians(self, mask):
        """Remove selected Gaussians."""
        import torch
        
        keep = ~mask
        
        self.means = torch.nn.Parameter(self.means.data[keep])
        self.scales = torch.nn.Parameter(self.scales.data[keep])
        self.rotations = torch.nn.Parameter(self.rotations.data[keep])
        self.opacities = torch.nn.Parameter(self.opacities.data[keep])
        self.features_dc = torch.nn.Parameter(self.features_dc.data[keep])
        self.features_rest = torch.nn.Parameter(self.features_rest.data[keep])
        
        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.denom = self.denom[keep]
        
        self._init_optimizer()
    
    def _extend_gaussians(self, means, scales, rotations, opacities, features_dc, features_rest):
        """Add new Gaussians to the model."""
        import torch
        
        self.means = torch.nn.Parameter(torch.cat([self.means.data, means]))
        self.scales = torch.nn.Parameter(torch.cat([self.scales.data, scales]))
        self.rotations = torch.nn.Parameter(torch.cat([self.rotations.data, rotations]))
        self.opacities = torch.nn.Parameter(torch.cat([self.opacities.data, opacities]))
        self.features_dc = torch.nn.Parameter(torch.cat([self.features_dc.data, features_dc]))
        self.features_rest = torch.nn.Parameter(torch.cat([self.features_rest.data, features_rest]))
        
        n_new = len(means)
        self.xyz_gradient_accum = torch.cat([
            self.xyz_gradient_accum,
            torch.zeros(n_new, device=self.device)
        ])
        self.denom = torch.cat([
            self.denom,
            torch.zeros(n_new, device=self.device)
        ])
        
        self._init_optimizer()
    
    def _reset_opacity(self):
        """Reset opacity of all Gaussians."""
        import torch
        
        opacities_new = torch.min(
            self.opacities.data,
            torch.ones_like(self.opacities.data) * self._inverse_sigmoid(0.01)
        )
        self.opacities.data = opacities_new
    
    @staticmethod
    def _inverse_sigmoid(x):
        return np.log(x / (1 - x + 1e-10))
    
    def _save_checkpoint(self, iteration: int):
        """Save training checkpoint."""
        import torch
        
        checkpoint_dir = self.output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'iteration': iteration,
            'means': self.means.data.cpu().numpy(),
            'scales': self.scales.data.cpu().numpy(),
            'rotations': self.rotations.data.cpu().numpy(),
            'opacities': self.opacities.data.cpu().numpy(),
            'features_dc': self.features_dc.data.cpu().numpy(),
            'features_rest': self.features_rest.data.cpu().numpy(),
            'losses': self.losses,
        }
        
        torch.save(checkpoint, checkpoint_dir / f"checkpoint_{iteration:06d}.pt")
        
        # Also save as PLY
        from ..point_cloud.gaussian_init import GaussianParameters
        
        params = GaussianParameters(
            positions=checkpoint['means'],
            scales=checkpoint['scales'],
            rotations=checkpoint['rotations'],
            opacities=checkpoint['opacities'],
            features_dc=checkpoint['features_dc'],
            features_rest=checkpoint['features_rest'],
        )
        params.to_ply(self.output_dir / f"gaussians_{iteration:06d}.ply")


def train_gaussians(
    initial_params,
    images: List[np.ndarray],
    cameras: List,
    output_dir: Union[str, Path],
    num_iterations: int = 30000
) -> Dict:
    """
    Convenience function for training Gaussian Splatting.
    
    Args:
        initial_params: Initial GaussianParameters
        images: List of training images
        cameras: List of camera parameters
        output_dir: Output directory
        num_iterations: Number of training iterations
        
    Returns:
        Training results dictionary
    """
    config = TrainingConfig(num_iterations=num_iterations)
    trainer = GaussianSplattingTrainer(config, output_dir)
    trainer.setup(initial_params, images, cameras)
    return trainer.train()


if __name__ == "__main__":
    print("Gaussian Splatting Trainer")
    print("Use: from gaussian_splatting import train_gaussians")
