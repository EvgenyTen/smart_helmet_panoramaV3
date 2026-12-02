from __future__ import annotations

import json, os, platform, sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
import torch

from . import DEMO_NOTICE


def na(value): return "N/A" if value is None or (isinstance(value, float) and pd.isna(value)) else value


def reproducibility_report(output: str | Path, seed: int, split_path: str | Path, model_config: dict, checkpoint: str | Path) -> None:
    packages = {}
    for name in ["opencv-python", "numpy", "scipy", "torch", "torchvision", "kornia", "scikit-image", "pandas", "matplotlib", "PyYAML", "PySide6"]:
        try: packages[name] = version(name)
        except PackageNotFoundError: packages[name] = "not installed"
    data = {"python_version": sys.version.split()[0], "packages": packages, "operating_system": platform.system() + " " + platform.release(),
            "cpu_architecture": platform.machine(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
            "cuda_version": torch.version.cuda or "N/A", "random_seed": seed, "dataset_split": Path(split_path).as_posix(),
            "model_configuration": model_config, "checkpoint": Path(checkpoint).as_posix() if Path(checkpoint).exists() else "N/A",
            "experiment_datetime_utc": datetime.now(timezone.utc).isoformat()}
    path = Path(output); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_missing_artifacts(path: str | Path, missing: list[tuple[str, str]]) -> None:
    lines = ["# Missing Thesis Artifacts", "", "Artifacts below were not fabricated.", ""]
    for artifact, requirement in missing: lines.append(f"- `{artifact}` — requires {requirement}.")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_captions(path: str | Path, artifacts: list[Path]) -> None:
    captions = {"training_loss": "Training and validation loss produced by the ResidualAlignmentNet training run.",
                "runtime_breakdown": "Measured runtime breakdown of the spherical panorama reconstruction pipeline.",
                "method_comparison": "Comparison of implemented reconstruction modes using stored run metrics.",
                "main_window": "Smart Helmet Panorama desktop application with the five research workflow tabs."}
    lines = ["# Thesis Figure Captions", ""]
    for index, artifact in enumerate(sorted(artifacts), 1):
        key = next((k for k in captions if k in artifact.stem), None)
        text = captions.get(key, f"Software-generated artifact: {artifact.stem.replace('_', ' ')}.")
        lines += [f"Figure X.{index}. {text}", "", "Source: developed by the author.", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
