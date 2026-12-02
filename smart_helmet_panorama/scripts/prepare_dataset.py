from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smart_helmet_panorama.config import load_yaml
from smart_helmet_panorama.dataset import discover_captures, split_captures, validation_report
from smart_helmet_panorama.demo import generate_demo

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/training.yaml"); parser.add_argument("--dataset"); parser.add_argument("--demo", action="store_true"); args = parser.parse_args()
    cfg = load_yaml(args.config)
    if args.demo:
        generate_demo(cfg["demo_root"], cfg.get("maps_dir", "artifacts/maps")); captures = discover_captures(cfg["demo_root"]); demo = True
    else:
        dataset_root = args.dataset or cfg["dataset_root"]; captures = discover_captures(dataset_root); demo = False
        if not captures: raise SystemExit(f"No valid research captures found in {dataset_root}. Add C1-C8 captures or pass --demo explicitly.")
    ratios = cfg["split"]; frame = split_captures(captures, cfg["seed"], (ratios["train"], ratios["val"], ratios["test"]))
    out = Path(cfg.get("split_csv", "artifacts/metrics/dataset_split.csv")); out.parent.mkdir(parents=True, exist_ok=True); frame.to_csv(out, index=False)
    report = Path(cfg.get("reports_dir", "artifacts/reports")) / "dataset_validation.md"
    validation_report(captures, report, demo)
    print(f"Validated {len(captures)} captures; mode={'DEMO' if demo else 'RESEARCH'}; split={out}")
if __name__ == "__main__": main()
