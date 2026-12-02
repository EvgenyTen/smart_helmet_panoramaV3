from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .. import DEMO_NOTICE
from ..config import load_yaml
from ..reporting import reproducibility_report, write_captions, write_missing_artifacts
from ..visualization import plot_metric


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export stored experiment artifacts")
    parser.add_argument("--artifact-root", default="artifacts")
    parser.add_argument("--training-config", default="configs/training.yaml")
    args = parser.parse_args(argv)
    root = Path.cwd()
    artifact_root = root / args.artifact_root
    metrics = artifact_root / "metrics"
    figures = artifact_root / "figures"
    reports = artifact_root / "reports"
    for directory in (metrics, figures, reports):
        directory.mkdir(parents=True, exist_ok=True)

    evaluation = metrics / "evaluation_summary.csv"
    missing: list[tuple[str, str]] = []
    if evaluation.exists():
        frame = pd.read_csv(evaluation)
        plot_metric(frame, "Alignment Error", "Alignment error (px)", figures / "alignment_error_comparison.png", "Overlap alignment consistency")
        plot_metric(frame, "Runtime", "Runtime (ms)", figures / "runtime_comparison.png", "Reconstruction runtime")
        plot_metric(frame, "Seam Error", "Photometric difference", figures / "seam_error_comparison.png", "Seam photometric consistency")
        plot_metric(frame, "AI Activation Rate", "Activation rate", figures / "ai_activation_rate.png", "AI residual correction activation")
        if not plot_metric(frame, "SSIM", "SSIM", figures / "ssim_comparison.png", "Reference-based SSIM"):
            missing.append(("ssim_comparison.png", "scientifically valid ground-truth/reference panoramas"))
        if not plot_metric(frame, "PSNR", "PSNR (dB)", figures / "psnr_comparison.png", "Reference-based PSNR"):
            missing.append(("psnr_comparison.png", "scientifically valid ground-truth/reference panoramas"))
        frame.to_csv(metrics / "panorama_quality_comparison.csv", index=False)
        frame[["Method", "Runtime", "Data Mode"]].to_csv(metrics / "runtime_comparison.csv", index=False)
    else:
        missing.append(("evaluation_summary.csv", "a completed evaluation run"))

    split = metrics / "dataset_split.csv"
    if split.exists():
        split_frame = pd.read_csv(split)
        if "split" in split_frame:
            group_columns = [column for column in ("category", "split") if column in split_frame]
            summary = split_frame.groupby(group_columns).size().rename("capture_count").reset_index()
            if "category" not in summary: summary.insert(0, "category", "all")
            summary.assign(
                data_notice=DEMO_NOTICE if split_frame.capture_id.astype(str).str.contains("demo").all() else "NON-DEMO DATA"
            ).to_csv(metrics / "dataset_summary.csv", index=False)
        else:
            missing.append(("dataset_summary.csv", "a dataset split containing a split column"))
    else:
        missing.append(("dataset_summary.csv", "validated captures and dataset split"))
    if evaluation.exists() and "Data Mode" in pd.read_csv(evaluation, nrows=1).columns:
        mode = str(pd.read_csv(evaluation, nrows=1).iloc[0]["Data Mode"])
    else:
        mode = "DEMO" if split.exists() and pd.read_csv(split).capture_id.astype(str).str.contains("demo").all() else "RESEARCH"

    history = artifact_root / "logs/training_history.csv"
    if history.exists():
        pd.read_csv(history).to_csv(metrics / "training_results.csv", index=False)
    else:
        missing.append(("training_results.csv", "a completed ResidualAlignmentNet training run"))
    calibration = metrics / "calibration_results.csv"
    if calibration.exists():
        pd.read_csv(calibration).to_csv(metrics / "calibration_summary.csv", index=False)
    else:
        missing.append(("calibration_summary.csv", "real checkerboard images and calibrated extrinsics"))

    required = {
        "04_calibration_camera_parameters.png": (calibration, "real checkerboard calibration and estimated camera parameters"),
        "05_distortion_before_after.png": (figures / "distortion_before_after.png", "real calibration images and distortion coefficients"),
        "08_overlap_detection.png": (artifact_root / "maps/overlap_C1_C2.png", "real calibrated camera-to-sphere maps"),
        "09_orb_feature_matches.png": (figures / "orb_feature_matches.png", "real Smart Helmet overlap images"),
        "10_ai_feature_matches.png": (figures / "ai_feature_matches.png", "complete pretrained LoFTR weights and real Smart Helmet overlap images"),
        "11_residual_alignment_field.png": (figures / "residual_alignment_field.png", "a ResidualAlignmentNet run on real Smart Helmet overlaps"),
        "12_parallax_before_after.png": (figures / "parallax_before_after.png", "real near-object captures with measurable parallax"),
        "13_adaptive_seam.png": (figures / "adaptive_seam.png", "real calibrated overlap reconstruction"),
        "14_photometric_before_after.png": (figures / "photometric_before_after.png", "real illumination-change captures"),
    }
    for name, (source, requirement) in required.items():
        if mode == "DEMO" or not source.exists():
            missing.append((name, requirement))
    if not (metrics / "matching_comparison.csv").exists():
        missing.append(("matching_comparison.csv", "completed matcher evaluation"))

    proposed = metrics / "reconstruction_proposed.csv"
    if proposed.exists():
        reconstruction_frame = pd.read_csv(proposed)
        columns = [column for column in reconstruction_frame if column.endswith("_time_ms")]
        runtime = reconstruction_frame[columns].T.reset_index()
        runtime.columns = ["Stage", "Runtime (ms)"]
        source_row = reconstruction_frame.iloc[0]
        runtime["Data Mode"] = source_row.get("data_mode", "N/A")
        runtime["Source Capture"] = source_row.get("capture_id", "N/A")
        runtime["Method"] = source_row.get("method", "proposed")
        runtime["Compute Device"] = source_row.get("compute_device", "N/A")
        runtime.to_csv(metrics / "runtime_breakdown.csv", index=False)
        runtime_chart = runtime[["Stage", "Runtime (ms)"]].rename(columns={"Stage": "Method", "Runtime (ms)": "Runtime"})
        plot_metric(runtime_chart, "Runtime", "Runtime (ms)", figures / "runtime_breakdown.png", "Latest Proposed run: measured stage runtime")
    else:
        missing.append(("runtime_breakdown.csv", "a completed proposed reconstruction"))

    training_config_path = root / args.training_config
    if training_config_path.exists():
        config = load_yaml(training_config_path)
    else:
        config = {"seed": 42, "status": "training configuration not included in this portable package", "best_checkpoint": "artifacts/checkpoints/best_model.pt"}
        missing.append(("training.yaml", "the full training configuration used for model training"))
    reproducibility_report(reports / "reproducibility.json", config["seed"], split, config, root / config["best_checkpoint"])
    best_epoch: int | str = "N/A"
    training_time: float | str = "N/A"
    evaluated_captures: int | str = "N/A"
    if evaluation.exists():
        evaluation_frame = pd.read_csv(evaluation)
        if "Evaluated Captures" in evaluation_frame and not evaluation_frame.empty:
            evaluated_captures = int(evaluation_frame.iloc[0]["Evaluated Captures"])
    if history.exists():
        training_frame = pd.read_csv(history)
        best_epoch = int(training_frame.loc[training_frame.val_loss.idxmin(), "epoch"])
        training_time = float(training_frame.epoch_time_s.sum())
    capture_word = "capture" if evaluated_captures == 1 else "captures"
    report = [
        "# Experiment Report",
        "",
        f"**{DEMO_NOTICE}**" if mode == "DEMO" else "Synthetic smoke-test run" if "SYNTHETIC" in mode else "Research dataset run",
        "",
        f"- Dataset mode: {mode}",
        f"- Evaluated dataset size: {evaluated_captures} {capture_word}",
        f"- Best validation epoch: {best_epoch}",
        f"- Training time: {training_time} s",
        f"- Calibration statistics: {'available' if calibration.exists() else 'N/A — real checkerboard data missing'}",
        f"- Evaluation summary: {'available' if evaluation.exists() else 'N/A'}",
        "",
        "No unsupported scientific conclusions are made from demo data.",
    ]
    (reports / "experiment_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_missing_artifacts(reports / "missing_artifacts.md", missing)
    write_captions(reports / "thesis_captions.md", list(figures.glob("*.png")) + list((artifact_root / "screenshots").glob("*.png")))
    print(f"Exported thesis artifacts; mode={mode}; missing={len(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
