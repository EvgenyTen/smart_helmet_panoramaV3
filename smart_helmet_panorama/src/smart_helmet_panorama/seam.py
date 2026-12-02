from __future__ import annotations

import cv2
import numpy as np


def seam_cost(image_a: np.ndarray, image_b: np.ndarray, alignment_cost: np.ndarray | None = None,
              weights: dict | None = None) -> np.ndarray:
    weights = weights or {"colour": 1.0, "gradient": 0.6, "alignment": 0.5, "feature": 0.2}
    a = image_a.astype(np.float32) / 255; b = image_b.astype(np.float32) / 255
    colour = np.mean(np.abs(a - b), axis=2)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    grad_a = cv2.magnitude(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1))
    grad_b = cv2.magnitude(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1))
    gradient = np.abs(grad_a - grad_b)
    alignment = np.zeros_like(colour) if alignment_cost is None else alignment_cost.astype(np.float32)
    return weights["colour"] * colour + weights["gradient"] * gradient + weights["alignment"] * alignment


def dynamic_programming_seam(cost: np.ndarray, valid_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    height, width = cost.shape
    work = cost.copy()
    if valid_mask is not None:
        work[valid_mask == 0] = 1e6
    accumulated = work.copy(); parent = np.zeros((height, width), np.int8)
    for y in range(1, height):
        previous = np.pad(accumulated[y - 1], (1, 1), constant_values=1e9)
        candidates = np.stack([previous[:-2], previous[1:-1], previous[2:]], axis=0)
        choice = np.argmin(candidates, axis=0)
        accumulated[y] += candidates[choice, np.arange(width)]
        parent[y] = choice.astype(np.int8) - 1
    x = int(np.argmin(accumulated[-1])); path = np.empty(height, np.int32); path[-1] = x
    for y in range(height - 1, 0, -1):
        # Convert the compact int8 direction to a Python integer before adding
        # it to a potentially large column index. NumPy 2.x otherwise attempts
        # to coerce indices above 127 to int8 and raises OverflowError.
        step = int(parent[y, x])
        x = int(np.clip(x + step, 0, width - 1)); path[y - 1] = x
    mask = np.zeros((height, width), np.uint8)
    for y, x in enumerate(path): mask[y, :x + 1] = 255
    return mask, path
