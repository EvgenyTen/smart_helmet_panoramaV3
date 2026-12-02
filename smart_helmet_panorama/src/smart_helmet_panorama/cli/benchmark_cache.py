from __future__ import annotations

import argparse

from ..demo_benchmark import benchmark_cache


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark direct mapping and pre-calculated LUT mapping")
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)
    summary = benchmark_cache(args.input, args.config, args.repeats)
    print("CACHE_BENCHMARK " + summary.to_json(orient="records"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
