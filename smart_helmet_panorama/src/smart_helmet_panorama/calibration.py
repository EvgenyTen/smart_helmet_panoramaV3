from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .config import save_yaml
from .dataset import CAMERA_IDS, SUPPORTED_EXTENSIONS, read_image


class CalibrationError(RuntimeError):
    pass


def calibrate_camera(image_paths: list[Path], board: tuple[int, int], square_size: float) -> dict[str, Any]:
    if not image_paths:
        raise CalibrationError("No checkerboard images were provided")
    object_template = np.zeros((board[0] * board[1], 3), np.float32)
    object_template[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square_size
    object_points, image_points, used = [], [], []
    image_size = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for path in image_paths:
        gray = read_image(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        image_size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, board)
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            object_points.append(object_template.copy())
            image_points.append(corners)
            used.append(path.name)
    if len(object_points) < 3 or image_size is None:
        raise CalibrationError(f"At least 3 valid checkerboard views are required; found {len(object_points)}")
    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, image_size, None, None)
    per_view = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, distortion)
        per_view.append(float(cv2.norm(img, projected, cv2.NORM_L2) / len(projected)))
    return {"K": K.tolist(), "distortion": distortion.ravel().tolist(), "image_size": list(image_size),
            "rms_reprojection_error_px": float(rms), "per_view_error_px": per_view,
            "views_used": used, "rotation": None, "translation": None}


def run_calibration(calibration_dir: str | Path, board: tuple[int, int], square_size: float,
                    yaml_output: str | Path, csv_output: str | Path, figure_output: str | Path) -> dict:
    calibration_dir = Path(calibration_dir)
    missing = [camera for camera in CAMERA_IDS if not (calibration_dir / camera).is_dir()]
    if missing:
        raise CalibrationError("Missing checkerboard directories: " + ", ".join(str(calibration_dir / c) for c in missing))
    result = {"schema_version": 1, "model": "radial_tangential", "helmet_reference_camera": "C1", "extrinsics_status": "pending", "cameras": {}}
    rows = []
    for camera in CAMERA_IDS:
        images = sorted(p for p in (calibration_dir / camera).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        calibrated = calibrate_camera(images, board, square_size)
        result["cameras"][camera] = calibrated
        rows.append({"camera": camera, "fx": calibrated["K"][0][0], "fy": calibrated["K"][1][1],
                     "cx": calibrated["K"][0][2], "cy": calibrated["K"][1][2],
                     "reprojection_error_px": calibrated["rms_reprojection_error_px"],
                     "views_used": len(calibrated["views_used"]), "extrinsics": "N/A"})
    # Estimate camera-to-C1 transforms only from checkerboards observed in the same named frames.
    object_template = np.zeros((board[0] * board[1], 3), np.float32)
    object_template[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square_size
    poses: dict[str, dict[str, np.ndarray]] = {}
    for camera in CAMERA_IDS:
        poses[camera] = {}
        cal = result["cameras"][camera]; K = np.asarray(cal["K"]); distortion = np.asarray(cal["distortion"])
        for filename in cal["views_used"]:
            gray = read_image(calibration_dir / camera / filename, cv2.IMREAD_GRAYSCALE)
            found, corners = cv2.findChessboardCorners(gray, board) if gray is not None else (False, None)
            if found:
                ok, rvec, tvec = cv2.solvePnP(object_template, corners, K, distortion)
                if ok:
                    rotation, _ = cv2.Rodrigues(rvec); pose = np.eye(4); pose[:3, :3] = rotation; pose[:3, 3] = tvec.ravel(); poses[camera][filename] = pose
    graph: dict[str, list[tuple[str, np.ndarray]]] = {camera: [] for camera in CAMERA_IDS}
    for index, camera_a in enumerate(CAMERA_IDS):
        for camera_b in CAMERA_IDS[index + 1:]:
            shared = sorted(set(poses[camera_a]) & set(poses[camera_b]))
            if not shared: continue
            transforms = [poses[camera_a][name] @ np.linalg.inv(poses[camera_b][name]) for name in shared]
            mean = np.eye(4); mean[:3, :3] = Rotation.from_matrix(np.stack([t[:3, :3] for t in transforms])).mean().as_matrix(); mean[:3, 3] = np.mean([t[:3, 3] for t in transforms], axis=0)
            graph[camera_a].append((camera_b, mean)); graph[camera_b].append((camera_a, np.linalg.inv(mean)))
    transforms_to_reference = {"C1": np.eye(4)}; queue = ["C1"]
    while queue:
        camera_a = queue.pop(0)
        for camera_b, transform_a_from_b in graph[camera_a]:
            if camera_b not in transforms_to_reference:
                transforms_to_reference[camera_b] = transforms_to_reference[camera_a] @ transform_a_from_b; queue.append(camera_b)
    for camera, transform in transforms_to_reference.items():
        result["cameras"][camera]["rotation"] = transform[:3, :3].tolist(); result["cameras"][camera]["translation"] = transform[:3, 3].tolist()
    extrinsics_complete = len(transforms_to_reference) == len(CAMERA_IDS)
    result["extrinsics_status"] = "estimated" if extrinsics_complete else "incomplete_requires_shared_checkerboard_frames_or_loaded_extrinsics"
    save_yaml(result, yaml_output)
    frame = pd.DataFrame(rows); frame["extrinsics"] = frame["camera"].map(lambda camera: "estimated" if camera in transforms_to_reference else "N/A")
    Path(csv_output).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_output, index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(frame["camera"], frame["reprojection_error_px"], color="#2c6e9b")
    ax.set(xlabel="Camera", ylabel="RMS reprojection error (px)", title="Camera calibration reprojection error")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(figure_output, dpi=300); plt.close(fig)
    return result
