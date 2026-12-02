from __future__ import annotations

import cv2
import numpy as np


class InsufficientMatchesError(RuntimeError):
    pass


class ClassicalMatcher:
    def __init__(self, method: str = "orb", max_features: int = 1500, ratio: float = 0.75):
        self.method = method.lower(); self.ratio = ratio
        if self.method == "orb":
            self.detector = cv2.ORB_create(nfeatures=max_features)
            self.norm = cv2.NORM_HAMMING
        elif self.method == "sift":
            if not hasattr(cv2, "SIFT_create"):
                raise RuntimeError("SIFT is unavailable in this OpenCV build")
            self.detector = cv2.SIFT_create(nfeatures=max_features)
            self.norm = cv2.NORM_L2
        else:
            raise ValueError(f"Unsupported matcher: {method}")

    def match(self, image_a: np.ndarray, image_b: np.ndarray) -> dict:
        gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY) if image_a.ndim == 3 else image_a
        gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY) if image_b.ndim == 3 else image_b
        key_a, desc_a = self.detector.detectAndCompute(gray_a, None)
        key_b, desc_b = self.detector.detectAndCompute(gray_b, None)
        if desc_a is None or desc_b is None:
            return self._empty(len(key_a), len(key_b))
        raw = cv2.BFMatcher(self.norm).knnMatch(desc_a, desc_b, k=2)
        good = [first for pair in raw if len(pair) == 2 for first, second in [pair] if first.distance < self.ratio * second.distance]
        points_a = np.float32([key_a[m.queryIdx].pt for m in good]).reshape(-1, 2)
        points_b = np.float32([key_b[m.trainIdx].pt for m in good]).reshape(-1, 2)
        inliers = np.zeros(len(good), dtype=bool); transform = None; residuals = np.array([], dtype=np.float32)
        if len(good) >= 4:
            transform, inlier_mask = cv2.findHomography(points_a, points_b, cv2.USAC_MAGSAC, 3.0)
            if transform is not None and inlier_mask is not None:
                inliers = inlier_mask.ravel().astype(bool)
                projected = cv2.perspectiveTransform(points_a[:, None, :], transform)[:, 0, :]
                residuals = np.linalg.norm(projected[inliers] - points_b[inliers], axis=1)
        return {"points_a": points_a, "points_b": points_b, "confidence": np.ones(len(good), np.float32),
                "inliers": inliers, "transform": transform, "detected_features_a": len(key_a),
                "detected_features_b": len(key_b), "candidate_matches": len(good),
                "inlier_count": int(inliers.sum()), "inlier_ratio": float(inliers.mean()) if len(inliers) else 0.0,
                "mean_residual_error_px": float(residuals.mean()) if len(residuals) else None,
                "median_residual_error_px": float(np.median(residuals)) if len(residuals) else None,
                "keypoints_a": key_a, "keypoints_b": key_b, "matches": good}

    @staticmethod
    def _empty(count_a: int, count_b: int) -> dict:
        empty = np.empty((0, 2), np.float32)
        return {"points_a": empty, "points_b": empty.copy(), "confidence": np.empty(0, np.float32),
                "inliers": np.empty(0, bool), "transform": None, "detected_features_a": count_a,
                "detected_features_b": count_b, "candidate_matches": 0, "inlier_count": 0,
                "inlier_ratio": 0.0, "mean_residual_error_px": None, "median_residual_error_px": None,
                "keypoints_a": [], "keypoints_b": [], "matches": []}


def draw_matches(image_a: np.ndarray, image_b: np.ndarray, result: dict, maximum: int = 80) -> np.ndarray:
    matches = result.get("matches", [])[:maximum]
    return cv2.drawMatches(image_a, result.get("keypoints_a", []), image_b, result.get("keypoints_b", []),
                           matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
