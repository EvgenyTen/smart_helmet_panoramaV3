from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_helmet_panorama.config import load_yaml
from smart_helmet_panorama.dataset import discover_captures
from smart_helmet_panorama.reconstruction import reconstruct
from smart_helmet_panorama.reference import load_declared_reference


STAGES = [
    ("A: Mapping only", "mapping", False, False, "feather"),
    ("B: + local matching", "orb", False, False, "feather"),
    ("C: + AI correction (seam off)", "proposed", False, False, "feather"),
    ("D: + adaptive seam (seam on)", "proposed", True, False, "feather"),
    ("E: + photometric + multiband", "proposed", True, True, "multiband"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reconstruction ablation study")
    parser.add_argument("--dataset")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--config", default="configs/evaluation.yaml")
    parser.add_argument("--limit", type=int, default=0, help="Limit captures; zero evaluates all")
    args = parser.parse_args()
    evaluation_cfg = load_yaml(args.config)
    base = load_yaml(evaluation_cfg["reconstruction_config"])
    root = evaluation_cfg["demo_root"] if args.demo else (args.dataset or evaluation_cfg["dataset_root"])
    captures = discover_captures(root)
    if args.limit > 0:
        captures = captures[:args.limit]
    if not captures:
        raise SystemExit(f"No valid captures in {root}")

    details: list[dict] = []
    for name, mode, seam, photo, blend in STAGES:
        for capture in captures:
            cfg = copy.deepcopy(base)
            cfg["adaptive_seam"] = seam
            cfg["photometric"]["enabled"] = photo
            cfg["blend"] = blend
            reference = load_declared_reference(capture, cfg)
            result = reconstruct(capture.path, cfg, mode, reference)
            metric = result.metrics
            details.append({
                "Capture ID": capture.capture_id,
                "Ablation Stage": name,
                "Adaptive Seam": seam,
                "Photometric Correction": photo,
                "Blending": blend,
                "Alignment Error": metric.get("alignment_error_px", "N/A"),
                "SSIM": metric.get("ssim") if metric.get("ssim") is not None else "N/A",
                "PSNR": metric.get("psnr_db") if metric.get("psnr_db") is not None else "N/A",
                "Seam Error": metric.get("seam_photometric_difference", "N/A"),
                "Runtime": metric["runtime_ms"],
                "AI Activation Rate": metric["ai_activation_rate"],
                "Data Mode": metric.get("data_mode", "DEMO" if args.demo else "RESEARCH"),
            })

    detail_frame = pd.DataFrame(details)
    numeric_columns = ["Alignment Error", "SSIM", "PSNR", "Seam Error", "Runtime", "AI Activation Rate"]
    for column in numeric_columns:
        detail_frame[column] = pd.to_numeric(detail_frame[column], errors="coerce")
    summary = detail_frame.groupby("Ablation Stage", sort=False, as_index=False)[numeric_columns].mean()
    summary.insert(1, "Evaluated Captures", len(captures))
    summary["Data Mode"] = detail_frame["Data Mode"].iloc[0]
    if evaluation_cfg.get("output"):
        metrics_dir = Path(evaluation_cfg["output"]).parent
    else:
        metrics_dir = Path(evaluation_cfg.get("artifact_dir", base.get("artifact_root", "artifacts"))) / "metrics"
    out = metrics_dir / "ablation_study.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    detail_frame.to_csv(out.with_name("ablation_per_capture.csv"), index=False)
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
