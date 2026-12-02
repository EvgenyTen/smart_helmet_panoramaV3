from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def rays_to_spherical(rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rays = rays / np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
    longitude = np.arctan2(rays[..., 0], rays[..., 2])
    latitude = np.arcsin(np.clip(rays[..., 1], -1.0, 1.0))
    return longitude, latitude


def spherical_to_equirectangular(longitude: np.ndarray, latitude: np.ndarray,
                                  panorama_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    width, height = panorama_size
    if width <= 0 or height <= 0:
        raise ValueError("Panorama dimensions must be positive")
    u = ((longitude + np.pi) / (2 * np.pi)) * width
    v = ((np.pi / 2 - latitude) / np.pi) * height
    return np.mod(u, width), np.clip(v, 0, height - 1)


def camera_to_panorama_map(K: np.ndarray, rotation: np.ndarray, image_size: tuple[int, int],
                           panorama_size: tuple[int, int]) -> dict[str, np.ndarray]:
    width, height = image_size
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    homogeneous = np.stack([xs, ys, np.ones_like(xs)], axis=-1)
    rays_camera = homogeneous @ np.linalg.inv(K).T
    rays_helmet = rays_camera @ np.asarray(rotation, dtype=np.float64).T
    longitude, latitude = rays_to_spherical(rays_helmet)
    pano_u, pano_v = spherical_to_equirectangular(longitude, latitude, panorama_size)
    pano_width, pano_height = panorama_size
    pano_x, pano_y = np.meshgrid(np.arange(pano_width, dtype=np.float32), np.arange(pano_height, dtype=np.float32))
    pano_longitude = (pano_x / pano_width) * (2 * np.pi) - np.pi
    pano_latitude = np.pi / 2 - (pano_y / pano_height) * np.pi
    helmet_rays = np.stack([np.cos(pano_latitude) * np.sin(pano_longitude),
                            np.sin(pano_latitude),
                            np.cos(pano_latitude) * np.cos(pano_longitude)], axis=-1)
    camera_rays = helmet_rays @ np.asarray(rotation, dtype=np.float64)
    z = camera_rays[..., 2]
    inverse_x = K[0, 0] * camera_rays[..., 0] / np.maximum(z, 1e-12) + K[0, 2]
    inverse_y = K[1, 1] * camera_rays[..., 1] / np.maximum(z, 1e-12) + K[1, 2]
    coverage = (z > 0) & (inverse_x >= 0) & (inverse_x <= width - 1) & (inverse_y >= 0) & (inverse_y <= height - 1)
    inverse_x[~coverage] = -1; inverse_y[~coverage] = -1
    return {"pano_u": pano_u.astype(np.float32), "pano_v": pano_v.astype(np.float32),
            "source_x": xs, "source_y": ys, "valid": np.ones((height, width), np.uint8),
            "inverse_x": inverse_x.astype(np.float32), "inverse_y": inverse_y.astype(np.float32),
            "coverage": coverage.astype(np.uint8)}


def save_camera_map(path: str | Path, mapping: dict[str, np.ndarray], metadata: dict | None = None) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(mapping)
    if metadata:
        payload.update({f"meta_{key}": np.asarray(value) for key, value in metadata.items()})
    np.savez_compressed(path, **payload)


def load_camera_map(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def splat_to_panorama(image: np.ndarray, mapping: dict[str, np.ndarray], panorama_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    pano_width, pano_height = panorama_size
    if "inverse_x" in mapping and "inverse_y" in mapping:
        expected = (pano_height, pano_width)
        if mapping["inverse_x"].shape != expected:
            raise ValueError(f"Cached inverse map shape {mapping['inverse_x'].shape} does not match panorama {expected}")
        inverse_x = mapping["inverse_x"]
        inverse_y = mapping["inverse_y"]
        if "meta_image_size" in mapping:
            cached_width, cached_height = (int(value) for value in np.asarray(mapping["meta_image_size"]).ravel()[:2])
        elif "source_x" in mapping:
            cached_height, cached_width = mapping["source_x"].shape[:2]
        else:
            cached_height, cached_width = image.shape[:2]
        image_height, image_width = image.shape[:2]
        cached_aspect = cached_width / max(cached_height, 1)
        image_aspect = image_width / max(image_height, 1)
        if not np.isclose(cached_aspect, image_aspect, rtol=0.01):
            raise ValueError(
                f"Cached map image size {cached_width}x{cached_height} is incompatible with "
                f"input image size {image_width}x{image_height}"
            )
        if (cached_width, cached_height) != (image_width, image_height):
            inverse_x = inverse_x.copy()
            inverse_y = inverse_y.copy()
            valid_x = inverse_x >= 0
            valid_y = inverse_y >= 0
            inverse_x[valid_x] *= (image_width - 1) / max(cached_width - 1, 1)
            inverse_y[valid_y] *= (image_height - 1) / max(cached_height - 1, 1)
        panorama = cv2.remap(image, inverse_x, inverse_y, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mask = (mapping.get("coverage", mapping["inverse_x"] >= 0) > 0).astype(np.uint8) * 255
        return panorama, mask
    u = np.rint(mapping["pano_u"]).astype(np.int32) % pano_width
    v = np.clip(np.rint(mapping["pano_v"]).astype(np.int32), 0, pano_height - 1)
    panorama = np.zeros((pano_height, pano_width, 3), np.uint8)
    mask = np.zeros((pano_height, pano_width), np.uint8)
    panorama[v.ravel(), u.ravel()] = image.reshape(-1, 3)
    mask[v.ravel(), u.ravel()] = 255
    # Fill sparse forward-mapping holes without inventing geometry.
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    holes = (closed > 0) & (mask == 0)
    if holes.any():
        # Local raster-hole fill only; the calibrated coordinates themselves are unchanged.
        filled = cv2.dilate(panorama, kernel, iterations=1)
        panorama[holes] = filled[holes]
        mask[holes] = 255
    return panorama, mask
