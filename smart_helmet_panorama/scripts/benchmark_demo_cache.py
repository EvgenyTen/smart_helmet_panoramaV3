from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_helmet_panorama.demo_benchmark import benchmark_demo_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark direct spherical mapping against cached LUT remapping")
    parser.add_argument("--capture", default="data/demo/capture_demo_0001")
    parser.add_argument("--maps-dir", default="artifacts/demo/maps")
    parser.add_argument("--artifact-root", default="artifacts/demo")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    summary = benchmark_demo_cache(args.capture, args.maps_dir, args.artifact_root, args.repeats)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
