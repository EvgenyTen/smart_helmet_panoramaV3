from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ..config import load_yaml
from ..dataset import validate_capture
from ..reference import load_declared_reference
from ..reconstruction import reconstruct, save_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reconstruct a smart-helmet panorama")
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--mode",
        default="proposed",
        choices=["mapping", "orb", "pretrained_ai", "proposed"],
    )
    parser.add_argument("--config")
    parser.add_argument("--reference")
    parser.add_argument(
        "--adaptive-seam",
        choices=["config", "on", "off"],
        default="config",
        help="Override adaptive seam selection for the proposed method",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = args.config
    if config_path is None:
        root = Path(__file__).resolve().parents[3]
        standard = root / "configs/reconstruction.yaml"
        portable = root / "configs/locked_reconstruction_config.yaml"
        config_path = standard if standard.exists() else portable
    config = load_yaml(config_path)
    if args.adaptive_seam != "config":
        config["adaptive_seam"] = args.adaptive_seam == "on"
    capture = validate_capture(args.input)
    reference = cv2.imread(args.reference) if args.reference else load_declared_reference(capture, config)
    result = reconstruct(args.input, config, args.mode, reference)
    artifact_root = Path(config.get("artifact_root", "artifacts"))
    result_key = args.mode
    if args.mode == "proposed" and args.adaptive_seam != "config":
        result_key = f"proposed_seam_{args.adaptive_seam}"
    save_result(
        result,
        artifact_root / "figures" / f"panorama_{result_key}.png",
        artifact_root / "metrics" / f"reconstruction_{result_key}.csv",
    )
    print(result.metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
