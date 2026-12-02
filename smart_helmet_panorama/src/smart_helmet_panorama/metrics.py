from __future__ import annotations

import cv2
import numpy as np


def registration_errors(points_a: np.ndarray, points_b: np.ndarray, transform: np.ndarray | None = None) -> dict[str, float | None]:
    if len(points_a) == 0 or len(points_a) != len(points_b):
        return {"mean_px": None, "median_px": None}
    projected = points_a
    if transform is not None:
        projected = cv2.perspectiveTransform(points_a.astype(np.float32)[:, None], transform)[:, 0]
    errors = np.linalg.norm(projected - points_b, axis=1)
    return {"mean_px": float(errors.mean()), "median_px": float(np.median(errors))}


def seam_gradient_difference(image_a: np.ndarray, image_b: np.ndarray, seam_path: np.ndarray) -> float:
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY).astype(float)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY).astype(float)
    values = [abs(gray_a[y, x] - gray_b[y, x]) for y, x in enumerate(seam_path)]
    return float(np.mean(values))


def reference_metrics(image: np.ndarray, reference: np.ndarray | None) -> dict[str, float | None]:
    if reference is None:
        return {"ssim": None, "psnr_db": None}
    try:
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    except ImportError as exc:
        raise RuntimeError(
            "Reference-based SSIM/PSNR requires scikit-image. "
            "Install project dependencies with: python -m pip install -r requirements.txt"
        ) from exc
    if image.shape != reference.shape:
        raise ValueError("Reference and reconstructed panorama dimensions differ")
    psnr = float("inf") if np.array_equal(reference, image) else float(peak_signal_noise_ratio(reference, image, data_range=255))
    return {"ssim": float(structural_similarity(reference, image, channel_axis=2, data_range=255)),
            "psnr_db": psnr}
