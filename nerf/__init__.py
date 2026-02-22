"""
meshify3D NeRF Module — Local GPU Training & Rendering
Optimized for RTX 4060 8GB VRAM

Usage:
    python -m nerf.train --data ./data/patient_001 --method nerfacto
    python -m nerf.render --model ./outputs/patient_001 --camera orbit
    python -m nerf.export --model ./outputs/patient_001 --format ply
"""

__version__ = "1.0.0"
__gpu_target__ = "RTX 4060 8GB"
