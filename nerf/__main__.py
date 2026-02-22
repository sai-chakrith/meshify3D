"""
Entry point for: python -m nerf <command>

Usage:
    python -m nerf train --mesh mesh.ply --output out/
    python -m nerf render --model checkpoint.ckpt
    python -m nerf export --model checkpoint.ckpt --format all
    python -m nerf serve --model checkpoint.ckpt --port 8765
    python -m nerf gpu-check
"""

import sys
import argparse


def main():
    parser = argparse.ArgumentParser(
        prog="python -m nerf",
        description="meshify3D NeRF toolkit (RTX 4060 8GB optimized)",
    )
    parser.add_argument(
        "command",
        choices=["train", "render", "export", "serve", "gpu-check"],
        help="Subcommand to run",
    )
    args, remaining = parser.parse_known_args()

    if args.command == "train":
        from .train import main as cmd_main
    elif args.command == "render":
        from .render import main as cmd_main
    elif args.command == "export":
        from .export import main as cmd_main
    elif args.command == "serve":
        from .serve import main as cmd_main
    elif args.command == "gpu-check":
        from .utils.gpu_monitor import check_gpu_compatibility
        import json
        report = check_gpu_compatibility()
        print(json.dumps(report, indent=2))
        if report.get("compatible"):
            from .utils.gpu_monitor import GPUMonitor
            GPUMonitor().log_status()
        return

    sys.argv = [sys.argv[0]] + remaining
    cmd_main()


if __name__ == "__main__":
    main()
