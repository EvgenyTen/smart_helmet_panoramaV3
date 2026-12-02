from __future__ import annotations

import cv2
import numpy as np


def overlap_roi(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return None
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height = (int(value) for value in stats[component, :4])
    return x, y, width, height


def apply_local_homography(image_b: np.ndarray, overlap: np.ndarray, homography_a_to_b: np.ndarray) -> np.ndarray:
    """Warp only the target B overlap toward A; pixels outside the overlap are untouched."""
    roi = overlap_roi(overlap)
    if roi is None:
        return image_b.copy()
    x, y, width, height = roi
    try:
        b_to_a = np.linalg.inv(homography_a_to_b)
    except np.linalg.LinAlgError:
        return image_b.copy()
    crop = image_b[y:y + height, x:x + width]
    warped = cv2.warpPerspective(crop, b_to_a, (width, height), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT101)
    output = image_b.copy(); local_mask = overlap[y:y + height, x:x + width] > 0
    output_roi = output[y:y + height, x:x + width]; output_roi[local_mask] = warped[local_mask]
    return output


def apply_local_displacement(image_b: np.ndarray, overlap: np.ndarray, grid: np.ndarray,
                             model_input_size: tuple[int, int], strength: float = 1.0,
                             maximum_magnitude_px: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Upsample a 2-channel model grid and remap only the largest overlap component."""
    roi = overlap_roi(overlap)
    if roi is None:
        return image_b.copy(), np.zeros((*image_b.shape[:2], 2), np.float32)
    x, y, width, height = roi
    dense = np.stack([cv2.resize(grid[channel], (width, height), interpolation=cv2.INTER_CUBIC) for channel in range(2)], axis=-1)
    input_width, input_height = model_input_size
    dense[..., 0] *= width / max(input_width, 1); dense[..., 1] *= height / max(input_height, 1)
    dense *= float(strength)
    if maximum_magnitude_px is not None:
        magnitude = np.linalg.norm(dense, axis=2, keepdims=True)
        dense *= np.minimum(1.0, float(maximum_magnitude_px) / np.maximum(magnitude, 1e-6))
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    warped = cv2.remap(image_b[y:y + height, x:x + width], xx + dense[..., 0], yy + dense[..., 1],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    output = image_b.copy(); local_mask = overlap[y:y + height, x:x + width] > 0
    output_roi = output[y:y + height, x:x + width]; output_roi[local_mask] = warped[local_mask]
    full_field = np.zeros((*image_b.shape[:2], 2), np.float32); full_field[y:y + height, x:x + width] = dense
    return output, full_field


def visualise_field(image: np.ndarray, field: np.ndarray, step: int = 24) -> np.ndarray:
    output = image.copy()
    for y in range(step // 2, image.shape[0], step):
        for x in range(step // 2, image.shape[1], step):
            dx, dy = field[y, x]
            if abs(dx) + abs(dy) > 1e-3:
                cv2.arrowedLine(output, (x, y), (int(round(x + dx)), int(round(y + dy))), (0, 255, 255), 1, tipLength=.3)
    return output
