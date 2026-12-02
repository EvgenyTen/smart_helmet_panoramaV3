from __future__ import annotations

import argparse
from pathlib import Path

from ..calibration import CalibrationError, run_calibration
from ..config import load_yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate smart-helmet cameras")
    parser.add_argument("--config", default="configs/cameras.yaml")
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    try:
        result = run_calibration(
            cfg["calibration_dir"],
            tuple(cfg["checkerboard"]["inner_corners"]),
            cfg["checkerboard"]["square_size_m"],
            cfg["output"],
            "artifacts/metrics/calibration_results.csv",
            "artifacts/figures/calibration_reprojection_error.png",
        )
        print(f"Calibrated {len(result['cameras'])} cameras")
        return 0
    except CalibrationError as exc:
        report = Path("artifacts/reports/calibration_missing.md")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            "# Calibration unavailable\n\nNo parameters were invented.\n\n" + str(exc) + "\n",
            encoding="utf-8",
        )
        print(f"Calibration not run: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
