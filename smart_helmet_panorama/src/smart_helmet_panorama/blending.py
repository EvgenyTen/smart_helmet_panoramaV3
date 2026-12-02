from __future__ import annotations

import cv2
import numpy as np


def feather_blend(image_a: np.ndarray, image_b: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    da = cv2.distanceTransform((mask_a > 0).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((mask_b > 0).astype(np.uint8), cv2.DIST_L2, 3)
    total = da + db; wa = np.divide(da, total, out=np.zeros_like(da), where=total > 0); wb = 1 - wa
    out = image_a.astype(np.float32) * wa[..., None] + image_b.astype(np.float32) * wb[..., None]
    out[(mask_a == 0) & (mask_b == 0)] = 0
    return np.clip(out, 0, 255).astype(np.uint8)


def seam_feather_blend(image_a: np.ndarray, image_b: np.ndarray, alpha: np.ndarray,
                       mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """Feather a precomputed seam while preserving single-camera regions exactly."""
    weight_a = alpha.astype(np.float32) / 255.0
    only_a = (mask_a > 0) & (mask_b == 0)
    only_b = (mask_b > 0) & (mask_a == 0)
    weight_a[only_a] = 1.0
    weight_a[only_b] = 0.0
    out = image_a.astype(np.float32) * weight_a[..., None] + image_b.astype(np.float32) * (1.0 - weight_a[..., None])
    out[(mask_a == 0) & (mask_b == 0)] = 0
    return np.clip(out, 0, 255).astype(np.uint8)


def multiband_blend(image_a: np.ndarray, image_b: np.ndarray, alpha: np.ndarray, levels: int = 4) -> np.ndarray:
    a = image_a.astype(np.float32) / 255; b = image_b.astype(np.float32) / 255
    m = (alpha.astype(np.float32) / 255)[..., None]
    ga, gb, gm = [a], [b], [m]
    for _ in range(levels):
        if min(ga[-1].shape[:2]) < 4: break
        ga.append(cv2.pyrDown(ga[-1])); gb.append(cv2.pyrDown(gb[-1])); gm.append(cv2.pyrDown(gm[-1]))
    la, lb = [ga[-1]], [gb[-1]]
    for i in range(len(ga) - 1, 0, -1):
        size = (ga[i - 1].shape[1], ga[i - 1].shape[0])
        la.append(ga[i - 1] - cv2.pyrUp(ga[i], dstsize=size)); lb.append(gb[i - 1] - cv2.pyrUp(gb[i], dstsize=size))
    blended = []
    for x, y, mask in zip(la, lb, reversed(gm)):
        if mask.ndim == 2:
            mask = mask[..., None]
        blended.append(x * mask + y * (1 - mask))
    out = blended[0]
    for layer in blended[1:]: out = cv2.pyrUp(out, dstsize=(layer.shape[1], layer.shape[0])) + layer
    return np.clip(out * 255, 0, 255).astype(np.uint8)
