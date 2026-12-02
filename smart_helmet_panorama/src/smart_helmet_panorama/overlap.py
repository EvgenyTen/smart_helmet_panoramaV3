from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from .dataset import write_image


def overlap_mask(mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    if mask_a.shape != mask_b.shape:
        raise ValueError("Overlap masks must have identical dimensions")
    return ((mask_a > 0) & (mask_b > 0)).astype(np.uint8) * 255


def overlap_statistics(mask: np.ndarray, valid_a: np.ndarray | None = None, valid_b: np.ndarray | None = None) -> dict[str, float | int]:
    binary = mask > 0
    pixels = int(binary.sum())
    columns = np.flatnonzero(binary.any(axis=0))
    width = int(len(columns))
    total = int(mask.size)
    valid_union = binary if valid_a is None else ((valid_a > 0) | (valid_b > 0))
    return {"overlap_width_px": width, "overlap_pixels": pixels,
            "panorama_percentage": 100.0 * pixels / max(total, 1),
            "valid_image_area_pixels": int(valid_union.sum())}


def save_overlap(path: str | Path, mask: np.ndarray) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    write_image(path, mask)
