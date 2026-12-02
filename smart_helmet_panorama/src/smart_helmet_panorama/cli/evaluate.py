from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import pandas as pd

from ..config import load_yaml
from ..dataset import discover_captures
from ..reference import load_declared_reference
from ..reconstruction import reconstruct
from ..visualization import plot_metric


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate panorama reconstruction modes")
    parser.add_argument("--config", default="configs/evaluation.yaml")
    parser.add_argument("--dataset")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    reconstruction_cfg = load_yaml(cfg["reconstruction_config"])
    dataset_root = args.dataset or (cfg["demo_root"] if args.demo else cfg["dataset_root"])
    captures = discover_captures(dataset_root)
    if not captures:
        requested_mode = "demo" if args.demo else "research"
        raise SystemExit(f"No valid {requested_mode} captures available in {dataset_root}")
    metadata_mode = str(captures[0].metadata.get("dataset_type", captures[0].metadata.get("dataset_mode", ""))).upper()
    if args.demo:
        data_mode = "DEMO"
    elif "SYNTHETIC_SMOKE_TEST" in metadata_mode:
        data_mode = "SYNTHETIC_SMOKE_TEST"
    elif "SYNTHETIC" in metadata_mode:
        data_mode = "SYNTHETIC"
    else:
        data_mode = "RESEARCH"

    modes = cfg.get("modes", cfg.get("methods", ["mapping", "orb", "pretrained_ai", "proposed_seam_off", "proposed_seam_on"]))
    rows = []
    per_capture_rows = []
    total_jobs = len(modes) * len(captures)
    completed_jobs = 0
    print(
        "EVALUATION_START "
        + json.dumps(
            {"captures": len(captures), "methods": len(modes), "total_jobs": total_jobs},
            ensure_ascii=True,
        ),
        flush=True,
    )
    for method in modes:
        method_rows = []
        method_cfg = copy.deepcopy(reconstruction_cfg)
        actual_method = method
        seam_mode = "N/A"
        if method in {"proposed_seam_off", "proposed_seam_on"}:
            actual_method = "proposed"
            seam_mode = "OFF" if method.endswith("off") else "ON"
            method_cfg["adaptive_seam"] = seam_mode == "ON"
        elif method == "proposed":
            seam_mode = "ON" if method_cfg.get("adaptive_seam", True) else "OFF"
        for capture in captures:
            print(
                "EVALUATION_ITEM "
                + json.dumps(
                    {
                        "current": completed_jobs + 1,
                        "total": total_jobs,
                        "method": method,
                        "capture_id": capture.capture_id,
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )
            try:
                reference = load_declared_reference(capture, method_cfg)
                result = (reconstruct(capture.path, method_cfg, actual_method, reference)
                          if reference is not None else reconstruct(capture.path, method_cfg, actual_method))
                metrics = result.metrics
                unavailable = next(
                    (row["ai_matcher_unavailable"] for row in result.pair_metrics if row.get("ai_matcher_unavailable")),
                    None,
                )
                detail = {
                    "Capture ID": capture.capture_id,
                    "Method": method,
                    "Adaptive Seam": seam_mode,
                    "Alignment Error": metrics.get("alignment_error_px") if not unavailable else "N/A",
                    "Median Overlap Error": metrics.get("median_overlap_error_px") if not unavailable else "N/A",
                    "Inlier Ratio": metrics.get("inlier_ratio") if not unavailable else "N/A",
                    "SSIM": metrics.get("ssim") if metrics.get("ssim") is not None else "N/A",
                    "PSNR": metrics.get("psnr_db") if metrics.get("psnr_db") is not None else "N/A",
                    "Seam Error": metrics.get("seam_photometric_difference") if not unavailable else "N/A",
                    "Runtime": metrics.get("runtime_ms") if not unavailable else "N/A",
                    "AI Activated Pairs": metrics.get("ai_activated_pairs") if not unavailable else "N/A",
                    "Evaluated Overlap Pairs": metrics.get("evaluated_overlap_pairs") if not unavailable else "N/A",
                    "AI Activation Rate": metrics.get("ai_activation_rate") if not unavailable else "N/A",
                    "Data Mode": data_mode,
                    "Status": unavailable or "completed",
                }
            except RuntimeError as exc:
                detail = {
                    "Capture ID": capture.capture_id,
                    "Method": method,
                    "Adaptive Seam": seam_mode,
                    "Alignment Error": "N/A",
                    "Median Overlap Error": "N/A",
                    "Inlier Ratio": "N/A",
                    "SSIM": "N/A",
                    "PSNR": "N/A",
                    "Seam Error": "N/A",
                    "Runtime": "N/A",
                    "AI Activated Pairs": "N/A",
                    "Evaluated Overlap Pairs": "N/A",
                    "AI Activation Rate": "N/A",
                    "Data Mode": data_mode,
                    "Status": str(exc),
                }
            method_rows.append(detail)
            per_capture_rows.append(detail)
            completed_jobs += 1
            print(
                "EVALUATION_PROGRESS "
                + json.dumps(
                    {
                        "completed": completed_jobs,
                        "total": total_jobs,
                        "method": method,
                        "capture_id": capture.capture_id,
                        "status": detail["Status"],
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )

        method_frame = pd.DataFrame(method_rows)
        completed = method_frame.Status.eq("completed")
        def mean_metric(column: str):
            numeric = pd.to_numeric(method_frame.loc[completed, column], errors="coerce").dropna()
            return float(numeric.mean()) if not numeric.empty else "N/A"
        completed_count = int(completed.sum())
        failed_count = len(method_frame) - completed_count
        status = "completed" if failed_count == 0 else f"completed {completed_count}/{len(method_frame)}; {failed_count} failed or unavailable"
        failure_details = " | ".join(dict.fromkeys(method_frame.loc[~completed, "Status"].astype(str))) if failed_count else ""
        runtime_values = pd.to_numeric(method_frame["Runtime"], errors="coerce").dropna()
        activated_total = pd.to_numeric(method_frame.loc[completed, "AI Activated Pairs"], errors="coerce").sum()
        evaluated_pair_total = pd.to_numeric(method_frame.loc[completed, "Evaluated Overlap Pairs"], errors="coerce").sum()
        rows.append(
            {
                "Method": method,
                "Adaptive Seam": seam_mode,
                "Alignment Error": mean_metric("Alignment Error"),
                "Median Overlap Error": mean_metric("Median Overlap Error"),
                "Inlier Ratio": mean_metric("Inlier Ratio"),
                "SSIM": mean_metric("SSIM"),
                "PSNR": mean_metric("PSNR"),
                "Seam Error": mean_metric("Seam Error"),
                "Runtime": mean_metric("Runtime"),
                "Total Runtime": float(runtime_values.sum()) if not runtime_values.empty else "N/A",
                "AI Activated Pairs": int(activated_total),
                "Evaluated Overlap Pairs": int(evaluated_pair_total),
                "AI Activation Rate": float(activated_total / evaluated_pair_total) if evaluated_pair_total else 0.0,
                "Evaluated Captures": len(method_frame),
                "Completed Captures": completed_count,
                "Failed Captures": failed_count,
                "Data Mode": data_mode,
                "Status": status,
                "Failure Details": failure_details,
            }
        )
    output = Path(cfg["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    frame.to_csv(temporary_output, index=False)
    os.replace(temporary_output, output)
    per_capture_output = Path(cfg.get("per_capture_output", "artifacts/metrics/evaluation_per_capture.csv"))
    per_capture_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_per_capture = per_capture_output.with_suffix(per_capture_output.suffix + ".tmp")
    pd.DataFrame(per_capture_rows).to_csv(temporary_per_capture, index=False)
    os.replace(temporary_per_capture, per_capture_output)
    runtime_figure = Path(cfg.get("runtime_figure", "artifacts/figures/runtime_comparison.png"))
    plot_metric(frame, "Runtime", "Runtime (ms)", runtime_figure, "Reconstruction runtime")
    print(
        "EVALUATION_COMPLETE "
        + json.dumps(
            {
                "captures": len(captures),
                "methods": len(modes),
                "total_jobs": total_jobs,
                "completed_jobs": int(frame["Completed Captures"].sum()),
                "failed_jobs": int(frame["Failed Captures"].sum()),
                "methods_with_failures": frame.loc[frame["Failed Captures"] > 0, "Method"].astype(str).tolist(),
            },
            ensure_ascii=True,
        ),
        flush=True,
    )
    print(f"Saved {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
