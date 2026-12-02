from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def build_undistort_lut(K: np.ndarray, distortion: np.ndarray, image_size: tuple[int, int],
                        model: str = "radial_tangential") -> tuple[np.ndarray, np.ndarray]:
    if model == "radial_tangential":
        return cv2.initUndistortRectifyMap(K, distortion, None, K, image_size, cv2.CV_32FC1)
    if model == "fisheye":
        return cv2.fisheye.initUndistortRectifyMap(K, distortion, np.eye(3), K, image_size, cv2.CV_32FC1)
    raise ValueError(f"Unsupported distortion model: {model}")


def save_lut(path: str | Path, x_map: np.ndarray, y_map: np.ndarray) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x_map=x_map.astype(np.float32), y_map=y_map.astype(np.float32))


def load_lut(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["x_map"], data["y_map"]


def benchmark_undistortion(image: np.ndarray, K: np.ndarray, distortion: np.ndarray, repeats: int = 10) -> dict[str, float]:
    size = (image.shape[1], image.shape[0])
    start = perf_counter()
    for _ in range(repeats):
        cv2.undistort(image, K, distortion)
    direct_ms = (perf_counter() - start) * 1000 / repeats
    x_map, y_map = build_undistort_lut(K, distortion, size)
    start = perf_counter()
    for _ in range(repeats):
        cv2.remap(image, x_map, y_map, cv2.INTER_LINEAR)
    lut_ms = (perf_counter() - start) * 1000 / repeats
    return {"direct_runtime_ms": direct_ms, "lut_runtime_ms": lut_ms, "speedup": direct_ms / max(lut_ms, 1e-9)}
