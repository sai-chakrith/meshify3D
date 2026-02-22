"""
Pipeline Context Loader

Aggregates outputs from the Meshify3D pipeline into structured
context that can be fed to an LLM for informed Q&A.

Loads:
- Fracture detection results (JSON)
- Classification reports (TXT)
- Mesh statistics (vertex/face counts, file sizes)
- Segmentation summaries
- Augmentation and model architecture configs
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union


class PipelineContextLoader:
    """
    Loads and formats pipeline outputs into LLM-ready context.

    Usage:
        loader = PipelineContextLoader("/path/to/pipeline/output")
        context = loader.build_context()
        # Pass `context` to GeminiVisionProvider.ask(question, context)
    """

    def __init__(self, output_dir: Union[str, Path]):
        self.output_dir = Path(output_dir)

    def build_context(
        self,
        include_fractures: bool = True,
        include_mesh_stats: bool = True,
        include_segmentation: bool = True,
        include_model_info: bool = False,
    ) -> str:
        """
        Build a complete structured context string from pipeline outputs.

        Returns:
            Formatted text block suitable for LLM context injection.
        """
        sections = []

        if include_fractures:
            fracture_ctx = self._load_fracture_context()
            if fracture_ctx:
                sections.append(fracture_ctx)

        if include_mesh_stats:
            mesh_ctx = self._load_mesh_context()
            if mesh_ctx:
                sections.append(mesh_ctx)

        if include_segmentation:
            seg_ctx = self._load_segmentation_context()
            if seg_ctx:
                sections.append(seg_ctx)

        if include_model_info:
            model_ctx = self._load_model_architecture_context()
            if model_ctx:
                sections.append(model_ctx)

        if not sections:
            return "No pipeline data available for this patient."

        return "\n\n".join(sections)

    def _load_fracture_context(self) -> Optional[str]:
        """Load fracture detection results."""
        # Check common locations
        candidates = [
            self.output_dir / "fractures" / "fracture_results.json",
            self.output_dir / "fracture_results.json",
        ]

        for path in candidates:
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                return self._format_fracture_data(data)

        return None

    def _format_fracture_data(self, data: dict) -> str:
        """Format fracture JSON into readable context."""
        lines = ["=== FRACTURE DETECTION RESULTS ==="]

        for method, result in data.items():
            lines.append(f"\nMethod: {method.upper()}")
            has_fracture = result.get("has_fracture", False)
            lines.append(f"  Fracture detected: {'YES' if has_fracture else 'NO'}")

            affected = result.get("affected_vertebrae", [])
            if affected:
                lines.append(f"  Affected vertebrae: {', '.join(affected)}")

            confidences = result.get("vertebra_confidences", {})
            if confidences:
                lines.append("  Per-vertebra confidence scores:")
                for vert, conf in sorted(confidences.items()):
                    bar = "█" * int(float(conf) * 10)
                    lines.append(f"    {vert}: {float(conf):.2f} {bar}")

            overall = result.get("overall_confidence", 0)
            lines.append(f"  Overall confidence: {float(overall):.2f}")

        return "\n".join(lines)

    def _load_mesh_context(self) -> Optional[str]:
        """Load mesh statistics from generated mesh files."""
        mesh_dir = self.output_dir / "meshes"
        if not mesh_dir.exists():
            return None

        mesh_files = list(mesh_dir.glob("*.ply")) + list(mesh_dir.glob("*.obj"))
        if not mesh_files:
            return None

        lines = ["=== 3D MESH STATISTICS ==="]

        for mesh_file in sorted(mesh_files):
            name = mesh_file.stem
            size_kb = mesh_file.stat().st_size / 1024
            lines.append(f"  {name}: {size_kb:.1f} KB")

            # Try to get vertex/face counts from PLY header
            if mesh_file.suffix == ".ply":
                counts = self._parse_ply_header(mesh_file)
                if counts:
                    lines.append(f"    Vertices: {counts['vertices']:,}")
                    lines.append(f"    Faces: {counts['faces']:,}")

        return "\n".join(lines)

    def _load_segmentation_context(self) -> Optional[str]:
        """Load segmentation summary."""
        seg_dir = self.output_dir / "segmentation"
        if not seg_dir.exists():
            return None

        # Count segmented vertebrae
        individual_dir = seg_dir / "individual"
        search_dir = individual_dir if individual_dir.exists() else seg_dir

        mask_files = list(search_dir.glob("C*.nii.gz")) + list(
            search_dir.glob("vertebrae_C*.nii.gz")
        )

        if not mask_files:
            return None

        lines = ["=== SEGMENTATION SUMMARY ==="]
        lines.append(f"  Segmented vertebrae: {len(mask_files)}")

        for mf in sorted(mask_files):
            name = mf.stem.replace(".nii", "")
            size_kb = mf.stat().st_size / 1024
            lines.append(f"    {name}: {size_kb:.1f} KB")

        return "\n".join(lines)

    def _load_model_architecture_context(self) -> Optional[str]:
        """Load model architecture info (from Output_AWS_Client_H100)."""
        candidates = [
            self.output_dir / "model_architectures.json",
            self.output_dir.parent / "Output_AWS_Client_H100" / "server" / "output" / "model_architectures.json",
        ]

        for path in candidates:
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                lines = ["=== MODEL ARCHITECTURE ==="]
                for model_name, arch in data.items():
                    lines.append(f"\nModel: {model_name}")
                    for key, val in arch.items():
                        if isinstance(val, list):
                            lines.append(f"  {key}:")
                            for item in val:
                                lines.append(f"    - {item}")
                        else:
                            lines.append(f"  {key}: {val}")
                return "\n".join(lines)

        return None

    @staticmethod
    def _parse_ply_header(ply_path: Path) -> Optional[Dict[str, int]]:
        """Parse PLY file header to extract vertex and face counts."""
        try:
            with open(ply_path, "rb") as f:
                counts = {}
                for _ in range(30):  # Headers are short
                    line = f.readline().decode("ascii", errors="ignore").strip()
                    if line.startswith("element vertex"):
                        counts["vertices"] = int(line.split()[-1])
                    elif line.startswith("element face"):
                        counts["faces"] = int(line.split()[-1])
                    elif line == "end_header":
                        break
                return counts if counts else None
        except Exception:
            return None


def load_patient_context(
    pipeline_output_dir: Union[str, Path],
    include_model_info: bool = False,
) -> str:
    """
    Convenience function to load full patient context.

    Args:
        pipeline_output_dir: Root output directory for a pipeline run.
        include_model_info: Whether to include model architecture details.

    Returns:
        Formatted context string ready for LLM injection.
    """
    loader = PipelineContextLoader(pipeline_output_dir)
    return loader.build_context(include_model_info=include_model_info)
