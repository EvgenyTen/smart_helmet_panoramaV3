from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..config import load_yaml
from ..dataset import discover_captures, split_captures
from ..reporting import reproducibility_report
from ..training import train_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train ResidualAlignmentNet")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--dataset")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    dataset_root = (
        cfg.get("demo_root", "data/demo")
        if args.demo
        else (args.dataset or cfg.get("dataset_root", cfg.get("dataset")))
    )
    mode = (
        "DEMO"
        if args.demo
        else "SYNTHETIC"
        if "synthetic" in str(dataset_root).lower()
        else "RESEARCH"
    )
    captures = discover_captures(dataset_root)
    if not captures:
        raise SystemExit(f"No valid {mode.lower()} captures found in {dataset_root}.")

    split_path = Path(cfg.get("split_csv", "artifacts/metrics/dataset_split.csv"))
    if split_path.exists() and mode == "SYNTHETIC":
        split = pd.read_csv(split_path)
    else:
        ratios = cfg["split"]
        split = split_captures(
            captures,
            cfg["seed"],
            (ratios["train"], ratios["val"], ratios["test"]),
        )
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split.to_csv(split_path, index=False)
    by_id = {capture.capture_id: capture for capture in captures}
    train = [by_id[item] for item in split.loc[split.split == "train", "capture_id"]]
    validation_name = "validation" if "validation" in set(split.split) else "val"
    validation = [
        by_id[item]
        for item in split.loc[split.split == validation_name, "capture_id"]
    ]
    history = train_model(train, validation, cfg, args.resume)
    reproducibility_report(
        Path(cfg.get("reports_dir", "artifacts/reports")) / "reproducibility.json",
        cfg["seed"],
        split_path,
        cfg,
        cfg["best_checkpoint"],
    )
    print(
        f"Completed {len(history)} epochs on {mode} data; "
        f"best val loss={history.val_loss.min():.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
