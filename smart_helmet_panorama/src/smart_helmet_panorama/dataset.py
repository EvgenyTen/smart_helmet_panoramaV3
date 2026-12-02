from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd

from . import DEMO_NOTICE

CAMERA_IDS = tuple(f"C{i}" for i in range(1, 9))
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SIDE_PAIRS = tuple((f"C{i}", f"C{i + 1}") for i in range(1, 7)) + (("C7", "C1"),)


class DatasetValidationError(ValueError):
    pass


def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Unicode-safe OpenCV image loading on Windows and ordinary loading elsewhere."""
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(encoded, flags) if encoded.size else None
    except OSError:
        return None


def write_image(path: str | Path, image: np.ndarray, params: list[int] | None = None) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image, params or [])
    if not ok:
        raise OSError(f"Could not encode image: {path}")
    encoded.tofile(str(path))


@dataclass(frozen=True)
class Capture:
    capture_id: str
    category: str
    path: Path
    images: dict[str, Path]
    metadata: dict

    def load_images(self) -> dict[str, np.ndarray]:
        loaded: dict[str, np.ndarray] = {}
        for camera_id in CAMERA_IDS:
            image = read_image(self.images[camera_id], cv2.IMREAD_COLOR)
            if image is None:
                raise DatasetValidationError(f"Unreadable image: {self.images[camera_id]}")
            loaded[camera_id] = image
        return loaded


def _camera_files(path: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for item in path.iterdir():
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS:
            camera_id = item.stem.upper()
            if camera_id in CAMERA_IDS:
                if camera_id in files:
                    raise DatasetValidationError(f"Duplicate camera {camera_id} in {path}")
                files[camera_id] = item
            elif item.stem.upper().startswith("C"):
                raise DatasetValidationError(f"Invalid camera name {item.name} in {path}")
    return files


def validate_capture(path: str | Path, require_matching_dimensions: bool = True) -> Capture:
    path = Path(path)
    if not path.is_dir():
        raise DatasetValidationError(f"Capture directory not found: {path}")
    files = _camera_files(path)
    missing = sorted(set(CAMERA_IDS) - set(files))
    if missing:
        raise DatasetValidationError(f"Capture {path.name} is missing cameras: {', '.join(missing)}")
    if len(files) != 8:
        raise DatasetValidationError(f"Capture {path.name} must contain exactly eight camera images")
    dimensions = set()
    for camera_id, image_path in files.items():
        image = read_image(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise DatasetValidationError(f"Unreadable image for {camera_id}: {image_path}")
        dimensions.add(image.shape[:2])
    if require_matching_dimensions and len(dimensions) != 1:
        raise DatasetValidationError(f"Image dimensions do not match in capture {path.name}: {sorted(dimensions)}")
    metadata_path = path / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise DatasetValidationError(f"Invalid metadata in {metadata_path}: {exc}") from exc
    metadata.setdefault("capture_id", path.name)
    if metadata["capture_id"] != path.name:
        raise DatasetValidationError(f"Metadata capture_id does not match directory name: {path}")
    return Capture(path.name, path.parent.name, path, files, metadata)


def discover_captures(root: str | Path) -> list[Capture]:
    root = Path(root)
    if not root.exists():
        return []
    captures, errors = [], []
    candidates = [root] if root.is_dir() and root.name.lower().startswith("capture_") else []
    candidates.extend(p for p in root.rglob("capture_*") if p.is_dir())
    for path in sorted(set(candidates)):
        try:
            captures.append(validate_capture(path))
        except DatasetValidationError as exc:
            errors.append(str(exc))
    if errors:
        raise DatasetValidationError("Dataset validation failed:\n" + "\n".join(errors))
    ids = [capture.capture_id for capture in captures]
    duplicates = sorted({capture_id for capture_id in ids if ids.count(capture_id) > 1})
    if duplicates:
        raise DatasetValidationError(f"Duplicate capture IDs: {', '.join(duplicates)}")
    return captures


def split_captures(captures: Iterable[Capture], seed: int = 42,
                   ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)) -> pd.DataFrame:
    captures = list(captures)
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must sum to 1")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(captures))
    n = len(captures)
    exact = np.asarray(ratios) * n
    counts = np.floor(exact).astype(int)
    for split_index in np.argsort(-(exact - counts), kind="stable")[:n - int(counts.sum())]:
        counts[split_index] += 1
    n_train, n_val = int(counts[0]), int(counts[1])
    rows = []
    for position, index in enumerate(order):
        split = "train" if position < n_train else "val" if position < n_train + n_val else "test"
        capture = captures[int(index)]
        rows.append({"capture_id": capture.capture_id, "category": capture.category,
                     "split": split, "path": capture.path.as_posix(), "seed": seed})
    return pd.DataFrame(rows, columns=["capture_id", "category", "split", "path", "seed"]).sort_values("capture_id").reset_index(drop=True)


def overlapping_pairs(zenith_pairs: Iterable[Iterable[str]] | None = None) -> list[tuple[str, str]]:
    pairs = list(SIDE_PAIRS)
    for raw_pair in zenith_pairs or []:
        pair = tuple(raw_pair)
        if len(pair) != 2 or pair[0] not in CAMERA_IDS or pair[1] not in CAMERA_IDS:
            raise ValueError(f"Invalid configured overlap pair: {raw_pair}")
        if "C8" not in pair:
            raise ValueError(f"Additional overlap pair must include C8: {raw_pair}")
        if pair not in pairs and pair[::-1] not in pairs:
            pairs.append(pair)
    return pairs


def validation_report(captures: list[Capture], output: str | Path, demo: bool = False) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Dataset Validation Report", ""]
    if demo:
        lines += [f"**{DEMO_NOTICE}**", ""]
    lines += [f"Validated captures: {len(captures)}", "", "| Capture ID | Category | Dimensions |", "|---|---|---|"]
    for capture in captures:
        image = read_image(capture.images["C1"])
        lines.append(f"| {capture.capture_id} | {capture.category} | {image.shape[1]} × {image.shape[0]} |")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
