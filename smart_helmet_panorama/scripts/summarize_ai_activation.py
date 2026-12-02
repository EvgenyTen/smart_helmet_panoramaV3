from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize AI activation over overlap pairs")
    parser.add_argument("--input", default="artifacts/synthetic/tuning/balanced_test_raw.csv")
    parser.add_argument("--output", default="artifacts/synthetic/tuning/ai_activation_scope.csv")
    parser.add_argument("--method", default="proposed")
    parser.add_argument("--pairs-per-capture", type=int, default=7)
    args = parser.parse_args()
    if args.pairs_per_capture < 1:
        raise ValueError("pairs-per-capture must be positive")

    frame = pd.read_csv(args.input)
    selected = frame.loc[frame["method"].eq(args.method), ["capture_id", "ai_activation_rate"]].copy()
    if selected.empty:
        raise SystemExit(f"No rows for method {args.method!r} in {args.input}")
    selected["activated_overlap_pairs"] = (selected["ai_activation_rate"] * args.pairs_per_capture).round().astype(int)
    selected["checked_overlap_pairs"] = args.pairs_per_capture
    selected["activation_percent"] = selected["activated_overlap_pairs"] / selected["checked_overlap_pairs"] * 100
    selected["scope"] = "single_capture"

    activated = int(selected["activated_overlap_pairs"].sum())
    checked = int(selected["checked_overlap_pairs"].sum())
    aggregate = pd.DataFrame([{
        "capture_id": "ALL_HELD_OUT_CAPTURES",
        "ai_activation_rate": activated / checked,
        "activated_overlap_pairs": activated,
        "checked_overlap_pairs": checked,
        "activation_percent": activated / checked * 100,
        "scope": "held_out_dataset_aggregate",
    }])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([selected, aggregate], ignore_index=True).to_csv(output, index=False)
    print(f"Activated overlap pairs: {activated}/{checked} = {activated / checked * 100:.2f}%")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
