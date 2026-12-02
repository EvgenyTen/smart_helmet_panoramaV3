from __future__ import annotations

import numpy as np


def overlap_difference(image_a: np.ndarray, image_b: np.ndarray, mask: np.ndarray) -> float | None:
    valid = mask > 0
    if not valid.any(): return None
    return float(np.mean(np.abs(image_a.astype(np.float32)[valid] - image_b.astype(np.float32)[valid])))


def compensate_exposure(reference: np.ndarray, target: np.ndarray, mask: np.ndarray,
                        per_channel: bool = True, gain_limits: tuple[float, float] = (0.5, 2.0)) -> tuple[np.ndarray, np.ndarray]:
    valid = mask > 0
    if not valid.any():
        return target.copy(), np.ones(3, np.float32)
    ref = reference.astype(np.float32); tgt = target.astype(np.float32)
    if per_channel:
        ref_mean = ref[valid].mean(axis=0); target_mean = tgt[valid].mean(axis=0)
        gains = np.clip(ref_mean / np.maximum(target_mean, 1e-6), gain_limits[0], gain_limits[1])
    else:
        gains = np.repeat(np.clip(ref[valid].mean() / max(tgt[valid].mean(), 1e-6), gain_limits[0], gain_limits[1]), 3)
    corrected = np.clip(tgt * gains.reshape(1, 1, 3), 0, 255).astype(np.uint8)
    return corrected, gains.astype(np.float32)
