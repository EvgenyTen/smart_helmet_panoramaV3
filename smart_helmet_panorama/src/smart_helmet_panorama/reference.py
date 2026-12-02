from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .dataset import Capture, read_image
from .spherical_mapping import load_camera_map


def load_declared_reference(capture: Capture, reconstruction_cfg: dict) -> np.ndarray | None:
    """Load an explicitly declared reference panorama.

    Real captures never receive an inferred reference.  Synthetic captures may use
    ``source_panorama`` while any capture may explicitly declare
    ``reference_panorama`` in metadata.json.
    """
    dataset_type = str(capture.metadata.get("dataset_type", "")).upper()
    key = "reference_panorama" if capture.metadata.get("reference_panorama") else "source_panorama"
    raw_value = capture.metadata.get(key)
    if not raw_value or (key == "source_panorama" and "SYNTHETIC" not in dataset_type):
        return None

    raw_path = Path(raw_value)
    candidates = [raw_path]
    if not raw_path.is_absolute():
        candidates.extend([Path.cwd() / raw_path, capture.path / raw_path])
        candidates.extend(parent / raw_path for parent in capture.path.parents)
    source_path = next((path for path in candidates if path.is_file()), None)
    if source_path is None:
        return None

    width = int(reconstruction_cfg["panorama"]["width"])
    height = int(reconstruction_cfg["panorama"]["height"])
    reference = cv2.resize(read_image(source_path), (width, height), interpolation=cv2.INTER_AREA)
    maps_dir = Path(reconstruction_cfg.get("maps_dir", "artifacts/maps"))
    coverage = np.zeros((height, width), np.uint8)
    for camera in capture.images:
        map_path = maps_dir / f"{camera}_map.npz"
        if map_path.is_file():
            mapping = load_camera_map(map_path)
            if mapping.get("coverage", np.empty(0)).shape == coverage.shape:
                coverage = np.maximum(coverage, (mapping["coverage"] > 0).astype(np.uint8))
    if coverage.any():
        reference[coverage == 0] = 0
    return reference
