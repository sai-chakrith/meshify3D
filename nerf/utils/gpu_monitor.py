"""
GPU VRAM monitor for RTX 4060 8GB.
Prevents OOM by tracking usage and triggering cleanup.
"""

import gc
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


@dataclass
class GPUStatus:
    """Current GPU state."""
    name: str
    total_mb: float
    used_mb: float
    free_mb: float
    utilization_pct: float
    temperature_c: int

    @property
    def used_pct(self) -> float:
        return (self.used_mb / self.total_mb) * 100 if self.total_mb > 0 else 0

    @property
    def is_safe(self) -> bool:
        """True if VRAM usage is below 90%."""
        return self.used_pct < 90.0

    def __str__(self) -> str:
        return (
            f"GPU: {self.name} | "
            f"VRAM: {self.used_mb:.0f}/{self.total_mb:.0f} MB ({self.used_pct:.1f}%) | "
            f"Free: {self.free_mb:.0f} MB | "
            f"Util: {self.utilization_pct:.0f}% | "
            f"Temp: {self.temperature_c}°C"
        )


class GPUMonitor:
    """
    Monitors NVIDIA GPU for VRAM-constrained training.

    Usage:
        monitor = GPUMonitor(device_id=0, vram_limit_mb=7680)

        if monitor.can_allocate(1024):
            # safe to allocate ~1GB
            ...

        monitor.cleanup()  # force VRAM cleanup
    """

    def __init__(self, device_id: int = 0, vram_limit_mb: float = 7680):
        self.device_id = device_id
        self.vram_limit_mb = vram_limit_mb  # 7.5GB default for 8GB card
        self._nvml_initialized = False

        if NVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._nvml_initialized = True
            except Exception as e:
                logger.warning(f"Failed to initialize NVML: {e}")

    def get_status(self) -> GPUStatus:
        """Get current GPU status."""
        if self._nvml_initialized:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8")

                return GPUStatus(
                    name=name,
                    total_mb=info.total / 1024 / 1024,
                    used_mb=info.used / 1024 / 1024,
                    free_mb=info.free / 1024 / 1024,
                    utilization_pct=util.gpu,
                    temperature_c=temp,
                )
            except Exception as e:
                logger.warning(f"NVML query failed: {e}")

        if TORCH_AVAILABLE and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(self.device_id)
            reserved = torch.cuda.memory_reserved(self.device_id)
            allocated = torch.cuda.memory_allocated(self.device_id)
            total = props.total_memory

            return GPUStatus(
                name=props.name,
                total_mb=total / 1024 / 1024,
                used_mb=reserved / 1024 / 1024,
                free_mb=(total - reserved) / 1024 / 1024,
                utilization_pct=(allocated / total) * 100 if total > 0 else 0,
                temperature_c=-1,
            )

        return GPUStatus(
            name="Unknown",
            total_mb=0, used_mb=0, free_mb=0,
            utilization_pct=0, temperature_c=-1,
        )

    def can_allocate(self, requested_mb: float) -> bool:
        """Check if we can safely allocate the requested VRAM."""
        status = self.get_status()
        projected_usage = status.used_mb + requested_mb
        safe = projected_usage < self.vram_limit_mb

        if not safe:
            logger.warning(
                f"VRAM allocation check FAILED: "
                f"current={status.used_mb:.0f}MB + requested={requested_mb:.0f}MB = "
                f"{projected_usage:.0f}MB > limit={self.vram_limit_mb:.0f}MB"
            )
        return safe

    def cleanup(self):
        """Force VRAM cleanup."""
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
            logger.info("VRAM cache cleared")

    def log_status(self):
        """Log current GPU status."""
        status = self.get_status()
        level = logging.INFO if status.is_safe else logging.WARNING
        logger.log(level, str(status))

    def __del__(self):
        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def check_gpu_compatibility() -> dict:
    """
    Check if the current GPU is compatible with our NeRF pipeline.
    Returns a report dict.
    """
    report = {
        "compatible": False,
        "gpu_name": "Not detected",
        "vram_gb": 0,
        "cuda_available": False,
        "torch_version": "N/A",
        "recommendations": [],
    }

    if not TORCH_AVAILABLE:
        report["recommendations"].append(
            "Install PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cu121"
        )
        return report

    report["torch_version"] = torch.__version__
    report["cuda_available"] = torch.cuda.is_available()

    if not torch.cuda.is_available():
        report["recommendations"].append("CUDA not available. Install CUDA toolkit 12.1+")
        return report

    props = torch.cuda.get_device_properties(0)
    report["gpu_name"] = props.name
    report["vram_gb"] = round(props.total_mem / 1024**3, 1)

    if report["vram_gb"] >= 6:
        report["compatible"] = True

    if "4060" in props.name:
        report["recommendations"].append("Using RTX 4060 profile — VRAM optimized configs enabled")
        report["recommendations"].append(
            f"Available VRAM: {report['vram_gb']}GB — use nerfacto (5.5GB) or opennerf (7.2GB)"
        )
    elif report["vram_gb"] < 8:
        report["recommendations"].append(
            f"Low VRAM ({report['vram_gb']}GB) — use nerfacto only, increase downscale_factor"
        )

    cc = f"{props.major}.{props.minor}"
    report["compute_capability"] = cc
    if props.major >= 8:
        report["recommendations"].append(f"Compute capability {cc} — FP16/BF16 training supported")

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("GPU Compatibility Check for meshify3D NeRF")
    print("=" * 60)

    report = check_gpu_compatibility()
    for key, value in report.items():
        if key == "recommendations":
            print("\n  Recommendations:")
            for r in value:
                print(f"    - {r}")
        else:
            print(f"  {key}: {value}")

    print()
    if report["compatible"]:
        monitor = GPUMonitor()
        monitor.log_status()
