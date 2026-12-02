from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch

from .ai_matching import AvailableAIMatcher
from .blending import feather_blend, multiband_blend, seam_feather_blend
from .classical_matching import ClassicalMatcher, draw_matches
from .config import resolve_device, load_yaml
from .dataset import CAMERA_IDS, SIDE_PAIRS, overlapping_pairs, validate_capture, write_image
from .distortion import load_lut
from .metrics import reference_metrics
from .local_warp import apply_local_displacement, apply_local_homography, overlap_roi, visualise_field
from .overlap import overlap_mask
from .photometric import compensate_exposure, overlap_difference
from .residual_model import ResidualAlignmentNet
from .seam import dynamic_programming_seam, seam_cost
from .spherical_mapping import load_camera_map, splat_to_panorama

MODES = {"mapping", "orb", "pretrained_ai", "proposed"}
_AI_MATCHER_CACHE: dict[str, AvailableAIMatcher] = {}
_RESIDUAL_CACHE: dict[tuple[str,str], tuple | None] = {}


@dataclass
class ReconstructionResult:
    panorama: np.ndarray
    metrics: dict
    pair_metrics: list[dict]
    diagnostics: dict[str, np.ndarray]


def _load_residual(checkpoint: Path, device: torch.device):
    key=(str(checkpoint.resolve()),str(device))
    if key in _RESIDUAL_CACHE: return _RESIDUAL_CACHE[key]
    if not checkpoint.exists(): return None
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = state["config"]; model = ResidualAlignmentNet(tuple(cfg["grid_size"]), cfg.get("max_output_displacement_px", cfg["max_translation_px"] * 1.25))
    model.load_state_dict(state["model"]); model.to(device).eval(); _RESIDUAL_CACHE[key]=(model,cfg); return _RESIDUAL_CACHE[key]


def reconstruct(capture_path: str | Path, config: dict, mode: str = "proposed",
                reference: np.ndarray | None = None) -> ReconstructionResult:
    if mode not in MODES: raise ValueError(f"Unsupported mode {mode}; choose from {sorted(MODES)}")
    capture = validate_capture(capture_path); pano_size = (int(config["panorama"]["width"]), int(config["panorama"]["height"]))
    timing = {key: 0.0 for key in ["image_loading_time_ms", "undistortion_time_ms", "spherical_remapping_time_ms", "matching_time_ms", "ai_correction_time_ms", "local_warping_time_ms", "photometric_correction_time_ms", "seam_optimisation_time_ms", "blending_time_ms"]}
    total_start = perf_counter(); started = perf_counter(); images = capture.load_images(); timing["image_loading_time_ms"] = (perf_counter() - started) * 1000
    maps_dir = Path(config["maps_dir"]); warped, masks = {}, {}
    started = perf_counter()
    for camera in CAMERA_IDS:
        lut_path = maps_dir / f"{camera}_undistort.npz"
        if lut_path.exists():
            x_map, y_map = load_lut(lut_path)
            if x_map.shape != images[camera].shape[:2]: raise ValueError(f"Undistortion LUT size mismatch for {camera}")
            images[camera] = cv2.remap(images[camera], x_map, y_map, cv2.INTER_LINEAR)
    timing["undistortion_time_ms"] = (perf_counter() - started) * 1000
    started = perf_counter()
    for camera in CAMERA_IDS:
        map_path = maps_dir / f"{camera}_map.npz"
        if not map_path.exists(): raise FileNotFoundError(f"Missing pre-calculated spherical map: {map_path}")
        warped[camera], masks[camera] = splat_to_panorama(images[camera], load_camera_map(map_path), pano_size)
    timing["spherical_remapping_time_ms"] = (perf_counter() - started) * 1000
    matcher = ClassicalMatcher("orb"); pair_metrics = []; diagnostics: dict[str, np.ndarray] = {}
    ai_matcher = None
    if mode == "pretrained_ai":
        cache_key=str(resolve_device(config.get("device", "auto")))
        if cache_key not in _AI_MATCHER_CACHE: _AI_MATCHER_CACHE[cache_key]=AvailableAIMatcher(cache_key)
        ai_matcher=_AI_MATCHER_CACHE[cache_key]
    device = resolve_device(config.get("device", "auto")); residual = _load_residual(Path(config.get("residual_checkpoint", "artifacts/checkpoints/best_model.pt")), device) if mode == "proposed" else None
    pair_list = list(SIDE_PAIRS)
    camera_config = config.get("camera_config")
    if camera_config and Path(camera_config).exists(): pair_list = overlapping_pairs(load_yaml(camera_config).get("zenith_pairs"))
    for camera_a, camera_b in pair_list:
        pair_overlap = overlap_mask(masks[camera_a], masks[camera_b]); roi = overlap_roi(pair_overlap)
        if roi is None:
            pair_metrics.append({"pair": f"{camera_a}-{camera_b}", "matches": 0, "inlier_ratio": None,
                                 "median_residual_error_px": None, "pre_alignment_residual_px": None,
                                 "ai_activated": False, "ai_matcher_unavailable": None, "status": "no_overlap"})
            continue
        x, y, width, height = roi
        crop_a = warped[camera_a][y:y + height, x:x + width]
        crop_b = warped[camera_b][y:y + height, x:x + width]
        started = perf_counter()
        if mode == "mapping":
            match = {"points_a": np.empty((0, 2)), "points_b": np.empty((0, 2)), "transform": None}
            residual_px = None; inlier_ratio = None; unavailable = None
        elif mode == "pretrained_ai":
            if not ai_matcher.available:
                match = {"points_a": np.empty((0, 2)), "points_b": np.empty((0, 2)), "confidence": np.empty(0), "transform": None}
                unavailable = ai_matcher.reason
            else:
                match = ai_matcher.match(crop_a, crop_b); unavailable = None
                match["transform"], inlier_mask = cv2.findHomography(match["points_a"], match["points_b"], cv2.USAC_MAGSAC, 3.0) if len(match["points_a"]) >= 4 else (None, None)
            residual_px = float(np.median(np.linalg.norm(match["points_a"] - match["points_b"], axis=1))) if len(match["points_a"]) else None
            inlier_ratio = None
        else:
            match = matcher.match(crop_a, crop_b); unavailable = None
            residual_px = float(np.median(np.linalg.norm(match["points_a"] - match["points_b"], axis=1))) if len(match["points_a"]) else None
            inlier_ratio = match["inlier_ratio"]
        if mode != "mapping":
            timing["matching_time_ms"] += (perf_counter() - started) * 1000
        activated = bool(mode == "proposed" and residual is not None and residual_px is not None and residual_px > config["residual_threshold_px"])
        if mode in {"orb", "pretrained_ai"} and match.get("transform") is not None and camera_b != "C1":
            warped[camera_b] = apply_local_homography(warped[camera_b], pair_overlap, match["transform"])
        if activated:
            model, train_cfg = residual; started = perf_counter()
            size = (train_cfg["image_size"][1], train_cfg["image_size"][0])
            tensors = []
            for crop in (crop_a, crop_b):
                rgb = cv2.cvtColor(cv2.resize(crop, size), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                tensors.append(torch.from_numpy(rgb.transpose(2, 0, 1))[None].to(device))
            with torch.inference_mode(): field = model(*tensors).cpu().numpy()[0]
            inference_elapsed = (perf_counter() - started) * 1000
            timing["ai_correction_time_ms"] += inference_elapsed
            if camera_b != "C1":
                warp_started = perf_counter()
                before_local = warped[camera_b].copy(); warped[camera_b], full_field = apply_local_displacement(warped[camera_b], pair_overlap, field, size, config.get("local_warp_strength", 1.0), config.get("maximum_correction_magnitude_px"))
                diagnostics.setdefault("residual_alignment_field", visualise_field(before_local, full_field))
                diagnostics.setdefault("parallax_before_after", np.hstack([before_local, warped[camera_b]]))
                timing["local_warping_time_ms"] += (perf_counter() - warp_started) * 1000
        pair_metrics.append({"pair": f"{camera_a}-{camera_b}", "matches": len(match["points_a"]),
                             "inlier_ratio": inlier_ratio, "median_residual_error_px": match.get("median_residual_error_px", residual_px),
                             "pre_alignment_residual_px": residual_px,
                             "ai_activated": activated, "ai_matcher_unavailable": unavailable,
                             "status": unavailable or ("insufficient_matches" if mode != "mapping" and len(match["points_a"]) < config.get("minimum_matches", 8) else "completed")})
    panorama = np.zeros((pano_size[1], pano_size[0], 3), np.uint8); panorama_mask = np.zeros(panorama.shape[:2], np.uint8)
    seam_errors = []
    for camera in CAMERA_IDS:
        current, current_mask = warped[camera], masks[camera]
        if not panorama_mask.any(): panorama, panorama_mask = current.copy(), current_mask.copy(); continue
        overlap = overlap_mask(panorama_mask, current_mask)
        uncorrected_difference = overlap_difference(panorama, current, overlap)
        if config.get("photometric", {}).get("enabled") and mode == "proposed":
            photo_started = perf_counter()
            before = uncorrected_difference
            before_photometric = current.copy()
            limits = tuple(config["photometric"].get("gain_limits", [.5, 2.0]))
            current, _ = compensate_exposure(panorama, current, overlap, config["photometric"].get("per_channel", True), limits)
            after = overlap_difference(panorama, current, overlap)
            if before is not None: seam_errors.append({"before": before, "after": after})
            if before is not None: diagnostics.setdefault("photometric_before_after", np.hstack([before_photometric, current]))
            timing["photometric_correction_time_ms"] += (perf_counter() - photo_started) * 1000
        elif uncorrected_difference is not None:
            seam_errors.append({"before": uncorrected_difference, "after": uncorrected_difference})
        started = perf_counter()
        if mode == "proposed" and config.get("adaptive_seam", True) and overlap.any():
            alpha = np.where(panorama_mask > 0, 255, 0).astype(np.uint8)
            roi = overlap_roi(overlap)
            if roi is not None:
                x, y, width, height = roi
                local_overlap = overlap[y:y + height, x:x + width]
                local_cost = seam_cost(panorama[y:y + height, x:x + width], current[y:y + height, x:x + width],
                                       weights=config.get("seam_weights"))
                local_alpha, local_path = dynamic_programming_seam(local_cost, local_overlap)
                alpha_roi = alpha[y:y + height, x:x + width]
                alpha_roi[local_overlap > 0] = local_alpha[local_overlap > 0]
                if "adaptive_seam" not in diagnostics:
                    seam_view = cv2.addWeighted(panorama, .5, current, .5, 0)
                    for local_y, local_x in enumerate(local_path):
                        cv2.circle(seam_view, (x + int(local_x), y + local_y), 1, (0, 0, 255), -1)
                    diagnostics["adaptive_seam"] = seam_view
            alpha[(panorama_mask == 0) & (current_mask > 0)] = 0
            alpha[(panorama_mask > 0) & (current_mask == 0)] = 255
            seam_width = int(config.get("seam_width_px", 0))
            if seam_width > 1:
                kernel = seam_width if seam_width % 2 else seam_width + 1
                alpha = cv2.GaussianBlur(alpha, (kernel, kernel), 0)
        else:
            alpha = panorama_mask
        timing["seam_optimisation_time_ms"] += (perf_counter() - started) * 1000
        started = perf_counter()
        if config.get("blend") == "multiband" and mode == "proposed":
            panorama = multiband_blend(panorama, current, alpha, config.get("multiband_levels", 4))
        elif mode == "proposed" and config.get("adaptive_seam", True):
            panorama = seam_feather_blend(panorama, current, alpha, panorama_mask, current_mask)
        else:
            panorama = feather_blend(panorama, current, panorama_mask, current_mask)
        panorama_mask = cv2.bitwise_or(panorama_mask, current_mask); timing["blending_time_ms"] += (perf_counter() - started) * 1000
    timing["total_reconstruction_time_ms"] = (perf_counter() - total_start) * 1000
    valid_residuals = [row["median_residual_error_px"] for row in pair_metrics if row["median_residual_error_px"] is not None]
    refs = reference_metrics(panorama, reference)
    evaluated_pairs = [row for row in pair_metrics if row.get("status") != "no_overlap"]
    activated_pairs = int(sum(bool(row.get("ai_activated")) for row in evaluated_pairs))
    evaluated_pair_count = len(evaluated_pairs)
    metrics = {"capture_id": capture.capture_id, "method": mode, "data_mode": capture.metadata.get("dataset_type", capture.metadata.get("dataset_mode", "RESEARCH")),
               "compute_device": str(device),
               "adaptive_seam_enabled": bool(mode == "proposed" and config.get("adaptive_seam", True)),
               "alignment_error_px": float(np.mean(valid_residuals)) if valid_residuals else None,
               "median_overlap_error_px": float(np.median(valid_residuals)) if valid_residuals else None,
               "inlier_ratio": float(np.mean([r["inlier_ratio"] for r in pair_metrics if r["inlier_ratio"] is not None])) if any(r["inlier_ratio"] is not None for r in pair_metrics) else None,
               "seam_photometric_difference": float(np.mean([r["after"] for r in seam_errors])) if seam_errors else None,
               "ssim": refs["ssim"], "psnr_db": refs["psnr_db"],
               "runtime_ms": timing["total_reconstruction_time_ms"],
               "ai_activated_pairs": activated_pairs,
               "evaluated_overlap_pairs": evaluated_pair_count,
               "ai_activation_rate": float(activated_pairs / evaluated_pair_count) if evaluated_pair_count else 0.0,
               "insufficient_match_pairs": int(sum(row.get("status") == "insufficient_matches" for row in pair_metrics))}
    metrics.update(timing); return ReconstructionResult(panorama, metrics, pair_metrics, diagnostics)


def save_result(result: ReconstructionResult, output_image: str | Path, metrics_csv: str | Path) -> None:
    output_image, metrics_csv = Path(output_image), Path(metrics_csv); output_image.parent.mkdir(parents=True, exist_ok=True); metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    write_image(output_image, result.panorama)
    pd.DataFrame([result.metrics]).to_csv(metrics_csv, index=False)
    pd.DataFrame(result.pair_metrics).to_csv(metrics_csv.with_name(metrics_csv.stem + "_pairs.csv"), index=False)
    for name, image in result.diagnostics.items():
        write_image(output_image.parent / f"{name}.png", image)
