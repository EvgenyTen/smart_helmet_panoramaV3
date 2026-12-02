"""Measured comparison of runtime geometry calculation and cached LUT remapping."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import load_yaml
from .dataset import CAMERA_IDS, validate_capture
from .demo import _rotation
from .spherical_mapping import camera_to_panorama_map, load_camera_map, splat_to_panorama
from .synthetic_dataset import rotation_from_yaw_pitch_roll, synthetic_intrinsics


def _camera_geometry(camera_config: dict, image_size: tuple[int, int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    cameras = camera_config.get("cameras", {})
    geometry: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for camera in CAMERA_IDS:
        entry = cameras.get(camera, {})
        intrinsic_value = entry.get("intrinsic_matrix", entry.get("K"))
        rotation_value = entry.get("rotation_matrix", entry.get("rotation"))
        if intrinsic_value is not None and rotation_value is not None:
            geometry[camera] = (np.asarray(intrinsic_value, float), np.asarray(rotation_value, float))
        elif all(name in entry for name in ("yaw", "pitch", "roll", "hfov", "vfov")):
            intrinsic = synthetic_intrinsics(image_size[0], image_size[1], entry["hfov"], entry["vfov"])
            intrinsic[1, 1] *= -1
            rotation = rotation_from_yaw_pitch_roll(entry["yaw"], entry["pitch"], entry["roll"])
            geometry[camera] = (intrinsic, rotation)
    if len(geometry) == len(CAMERA_IDS):
        return geometry

    # The optional demo has a documented fixed camera model but no measured camera YAML.
    width, height = image_size
    focal = width / (2 * np.tan(np.deg2rad(141.0) / 2))
    intrinsic = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]], float)
    rotations = {f"C{i + 1}": _rotation(i * 360 / 7) for i in range(7)}
    rotations["C8"] = _rotation(0, -75)
    return {camera: (intrinsic, rotations[camera]) for camera in CAMERA_IDS}


def benchmark_cache(capture_path: str | Path, reconstruction_config: str | Path | dict,
                    repeats: int = 5) -> pd.DataFrame:
    """Benchmark equal numbers of direct and cached mapping measurements."""
    config = load_yaml(reconstruction_config) if not isinstance(reconstruction_config, dict) else reconstruction_config
    camera_config = load_yaml(config["camera_config"]) if Path(config["camera_config"]).is_file() else {}
    return _benchmark_cache(
        capture_path,
        config["maps_dir"],
        config.get("artifact_root", "artifacts"),
        repeats,
        (int(config["panorama"]["width"]), int(config["panorama"]["height"])),
        camera_config,
    )


def benchmark_demo_cache(capture_path: str | Path = "data/demo/capture_demo_0001",
                         maps_dir: str | Path = "artifacts/demo/maps",
                         artifact_root: str | Path = "artifacts/demo",
                         repeats: int = 3) -> pd.DataFrame:
    return _benchmark_cache(capture_path, maps_dir, artifact_root, repeats, (1400, 700), {})


def _benchmark_cache(capture_path: str | Path, maps_dir: str | Path, artifact_root: str | Path,
                     repeats: int, panorama_size: tuple[int, int], camera_config: dict) -> pd.DataFrame:
    if repeats < 1:
        raise ValueError("Benchmark repeats must be positive")
    capture = validate_capture(capture_path)
    images = capture.load_images()
    image_height, image_width = images["C1"].shape[:2]
    geometry = _camera_geometry(camera_config, (image_width, image_height))
    cached_maps = {camera: load_camera_map(Path(maps_dir) / f"{camera}_map.npz") for camera in CAMERA_IDS}

    # One untimed pass reduces one-off OpenCV initialization noise without hiding LUT loading.
    for camera in CAMERA_IDS:
        splat_to_panorama(images[camera], cached_maps[camera], panorama_size)

    rows: list[dict] = []
    for repeat in range(1, repeats + 1):
        started = perf_counter()
        for camera in CAMERA_IDS:
            intrinsic, rotation = geometry[camera]
            mapping = camera_to_panorama_map(intrinsic, rotation, (image_width, image_height), panorama_size)
            splat_to_panorama(images[camera], mapping, panorama_size)
        direct_ms = (perf_counter() - started) * 1000

        started = perf_counter()
        for camera in CAMERA_IDS:
            splat_to_panorama(images[camera], cached_maps[camera], panorama_size)
        cached_ms = (perf_counter() - started) * 1000

        rows.extend(
            [
                {"measurement": repeat, "method": "Direct calculation", "runtime_ms": direct_ms},
                {"measurement": repeat, "method": "Pre-calculated LUT", "runtime_ms": cached_ms},
            ]
        )

    raw = pd.DataFrame(rows)
    artifact_root = Path(artifact_root)
    metrics_dir = artifact_root / "metrics"
    figures_dir = artifact_root / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(metrics_dir / "lut_runtime_raw.csv", index=False)
    summary = raw.groupby("method", as_index=False).runtime_ms.agg(["mean", "median", "std"]).reset_index()
    direct_mean = float(summary.loc[summary.method == "Direct calculation", "mean"].iloc[0])
    cached_mean = float(summary.loc[summary.method == "Pre-calculated LUT", "mean"].iloc[0])
    summary["speedup_vs_direct"] = direct_mean / cached_mean
    summary["measurements_per_strategy"] = repeats
    summary["total_measurements"] = repeats * 2
    summary.to_csv(metrics_dir / "lut_runtime_comparison.csv", index=False)

    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    axis.bar(summary.method, summary["mean"], color=["#6f8fa8", "#2b6f96"])
    axis.set_ylabel("Runtime (ms)")
    axis.set_xlabel("Mapping strategy")
    axis.set_title("Direct spherical-map calculation vs cached LUT remapping")
    axis.grid(axis="y", alpha=0.25)
    axis.text(
        0.5,
        0.94,
        f"Measured mean speed-up: {direct_mean / cached_mean:.2f}x ({repeats} measurements per strategy)",
        transform=axis.transAxes,
        ha="center",
        va="top",
    )
    figure.tight_layout()
    figure.savefig(figures_dir / "lut_runtime_comparison.png", dpi=300)
    plt.close(figure)
    return summary
