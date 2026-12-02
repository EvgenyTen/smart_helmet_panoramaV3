from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import resolve_device, seed_everything, save_yaml, load_yaml
from .dataset import Capture, SIDE_PAIRS, overlapping_pairs, read_image
from .residual_model import ResidualAlignmentNet, smoothness_loss, upsample_displacement, warp_with_displacement
from .spherical_mapping import load_camera_map, splat_to_panorama


def early_stopping_allowed(epoch: int, minimum_epochs: int, patience_left: int) -> bool:
    return epoch >= minimum_epochs and patience_left <= 0


class SyntheticResidualDataset(Dataset):
    """Real/demo image content with a reproducible synthetic geometric target."""
    def __init__(self, captures: list[Capture], image_size: tuple[int, int], grid_size: tuple[int, int],
                 samples_per_capture: int = 4, max_translation: float = 5.0, seed: int = 42,
                 maps_dir: str | Path = "artifacts/maps", panorama_size: tuple[int, int] = (1400, 700),
                 max_rotation_deg: float = 2.0, max_perspective_fraction: float = .008,
                 elastic_amplitude: float = 1.0, blur_probability: float = .25,
                 pairs: list[tuple[str, str]] | None = None):
        if not captures: raise ValueError("Training requires at least one validated capture")
        self.captures = captures; self.image_size = tuple(image_size); self.grid_size = tuple(grid_size)
        self.samples_per_capture = samples_per_capture; self.max_translation = max_translation; self.seed = seed
        self.maps_dir = Path(maps_dir); self.panorama_size = tuple(panorama_size)
        self.max_rotation_deg = max_rotation_deg; self.max_perspective_fraction = max_perspective_fraction
        self.elastic_amplitude = elastic_amplitude; self.blur_probability = blur_probability
        self.pairs = pairs or list(SIDE_PAIRS)
        self._cache: dict[tuple[str, tuple[str, str]], tuple[np.ndarray, np.ndarray]] = {}

    def _overlap_pair(self, capture: Capture, pair: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
        cache_key = (capture.capture_id, pair)
        if cache_key in self._cache:
            return self._cache[cache_key]
        panoramas, masks = [], []
        for camera in pair:
            map_path = self.maps_dir / f"{camera}_map.npz"
            if not map_path.exists():
                raise FileNotFoundError(f"Training overlap extraction requires calibrated spherical map: {map_path}")
            image = read_image(capture.images[camera])
            pano, mask = splat_to_panorama(image, load_camera_map(map_path), self.panorama_size)
            panoramas.append(pano); masks.append(mask)
        overlap = ((masks[0] > 0) & (masks[1] > 0)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(overlap, 8)
        if count <= 1:
            raise ValueError(f"No calibrated overlap for {pair[0]}-{pair[1]} in {capture.capture_id}")
        component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, width, height = stats[component, :4]
        valid = labels[y:y + height, x:x + width] == component
        crops = []
        for pano in panoramas:
            crop = pano[y:y + height, x:x + width].copy(); crop[~valid] = 0; crops.append(crop)
        self._cache[cache_key] = (crops[0], crops[1])
        return self._cache[cache_key]

    def __len__(self): return len(self.captures) * self.samples_per_capture

    def __getitem__(self, index):
        capture = self.captures[index // self.samples_per_capture]
        pair = self.pairs[index % len(self.pairs)]
        overlap_a, overlap_b = self._overlap_pair(capture, pair)
        image = cv2.resize(overlap_a, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)
        image_b = cv2.resize(overlap_b, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        image_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rng = np.random.default_rng(self.seed + index)
        height, width = self.image_size; xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        dx, dy = rng.uniform(-self.max_translation, self.max_translation, size=2)
        theta = np.deg2rad(rng.uniform(-self.max_rotation_deg, self.max_rotation_deg)); cx, cy = (width - 1) / 2, (height - 1) / 2
        field_x = np.full_like(xx, dx) - theta * (yy - cy); field_y = np.full_like(yy, dy) + theta * (xx - cx)
        perspective = rng.uniform(-self.max_perspective_fraction, self.max_perspective_fraction, size=4)
        field_x += perspective[0] * (xx - cx) * (yy - cy) / max(height, 1) + perspective[1] * (yy - cy)
        field_y += perspective[2] * (xx - cx) * (yy - cy) / max(width, 1) + perspective[3] * (xx - cx)
        noise_x = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 8)
        noise_y = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 8)
        normaliser = max(float(np.std(noise_x)), float(np.std(noise_y)), 1e-6)
        field_x += noise_x / normaliser * self.elastic_amplitude; field_y += noise_y / normaliser * self.elastic_amplitude
        # OpenCV 5 validates remap inputs more strictly than OpenCV 4.  Keep the
        # public dependency on the tested 4.x branch, while also making the
        # displacement maps explicit, contiguous float32 arrays.
        map_x = np.ascontiguousarray(xx - field_x, dtype=np.float32)
        map_y = np.ascontiguousarray(yy - field_y, dtype=np.float32)
        moved = cv2.remap(image_b, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        gamma = float(rng.uniform(.85, 1.15)); contrast = float(rng.uniform(.9, 1.1)); brightness = float(rng.uniform(-.06, .06))
        moved = np.clip((moved ** gamma) * contrast + brightness + rng.normal(0, .008, moved.shape), 0, 1).astype(np.float32)
        if rng.random() < self.blur_probability: moved = cv2.GaussianBlur(moved, (3, 3), .6)
        target = np.stack([cv2.resize(field_x, (self.grid_size[1], self.grid_size[0]), interpolation=cv2.INTER_AREA),
                           cv2.resize(field_y, (self.grid_size[1], self.grid_size[0]), interpolation=cv2.INTER_AREA)]).astype(np.float32)
        return torch.from_numpy(image.transpose(2, 0, 1)), torch.from_numpy(moved.transpose(2, 0, 1)), torch.from_numpy(target)


def _epoch(model, loader, device, optimizer, weights):
    training = optimizer is not None; model.train(training); totals = np.zeros(4, float); batches = 0
    for image_a, image_b, target in loader:
        image_a, image_b, target = image_a.to(device), image_b.to(device), target.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        prediction = model(image_a, image_b)
        displacement = F.smooth_l1_loss(prediction, target)
        dense = upsample_displacement(prediction, image_a.shape[-2:])
        # The known field samples the perturbed second view back into the first view.
        warped = warp_with_displacement(image_b, dense)
        photometric = F.l1_loss(warped, image_a)
        smooth = smoothness_loss(prediction)
        loss = weights["displacement"] * displacement + weights["photometric"] * photometric + weights["smoothness"] * smooth
        if training: loss.backward(); optimizer.step()
        alignment = torch.linalg.vector_norm(prediction - target, dim=1).mean()
        totals += [loss.item(), alignment.item(), photometric.item(), 1]; batches += 1
    return {"loss": totals[0] / max(batches, 1), "alignment_error": totals[1] / max(batches, 1),
            "photometric_l1": totals[2] / max(batches, 1)}


def train_model(train_captures: list[Capture], val_captures: list[Capture], config: dict, resume: bool = False) -> pd.DataFrame:
    seed = int(config["seed"]); seed_everything(seed); device = resolve_device(config.get("device", "auto"))
    reports_dir = Path(config.get("reports_dir", "artifacts/reports")); reports_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(config, reports_dir / "effective_training_config.yaml")
    image_size, grid_size = tuple(config["image_size"]), tuple(config["grid_size"])
    pair_config = load_yaml(config["camera_config"]) if config.get("camera_config") and Path(config["camera_config"]).exists() else {}
    configured_pairs = overlapping_pairs(pair_config.get("zenith_pairs"))
    dataset_args = (config.get("maps_dir", "artifacts/maps"), tuple(config.get("panorama_size", [1400, 700])),
                    config.get("max_rotation_deg", 2.0), config.get("max_perspective_fraction", .008),
                    config.get("elastic_amplitude_px", 1.0), config.get("blur_probability", .25), configured_pairs)
    train_ds = SyntheticResidualDataset(train_captures, image_size, grid_size, config["samples_per_capture"], config["max_translation_px"], seed, *dataset_args)
    val_ds = SyntheticResidualDataset(val_captures or train_captures[-1:], image_size, grid_size, max(1, config["samples_per_capture"] // 2), config["max_translation_px"], seed + 10000, *dataset_args)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, num_workers=config["num_workers"], generator=generator)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"])
    model = ResidualAlignmentNet(grid_size, max_displacement=config.get("max_output_displacement_px", config["max_translation_px"] * 1.25)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1, factor=.5)
    start_epoch, history, best = 1, [], math.inf
    last_path, best_path = Path(config["last_checkpoint"]), Path(config["best_checkpoint"])
    last_path.parent.mkdir(parents=True, exist_ok=True)
    if resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False); model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"] + 1; best = state.get("best_val_loss", best)
        prior = Path(config.get("history", config.get("history_csv", "")))
        if prior.exists(): history = pd.read_csv(prior).to_dict("records")
    patience = int(config.get("early_stopping_patience", config.get("patience", 7)))
    minimum_epochs = int(config.get("min_epochs", 1)); patience_left = patience
    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        started = perf_counter(); train = _epoch(model, train_loader, device, optimizer, config["loss_weights"])
        with torch.no_grad(): val = _epoch(model, val_loader, device, None, config["loss_weights"])
        scheduler.step(val["loss"]); elapsed = perf_counter() - started
        dataset_types = {c.metadata.get("dataset_type", c.metadata.get("dataset_mode", "RESEARCH")) for c in train_captures}
        data_mode = "SYNTHETIC" if dataset_types == {"SYNTHETIC"} else "DEMO" if dataset_types == {"DEMO"} else "RESEARCH"
        row = {"epoch": epoch, "train_loss": train["loss"], "val_loss": val["loss"], "validation_loss": val["loss"],
               "learning_rate": optimizer.param_groups[0]["lr"], "mean_alignment_error": val["alignment_error"],
               "validation_alignment_error_px": val["alignment_error"], "train_photometric_l1": train["photometric_l1"],
               "validation_photometric_l1": val["photometric_l1"], "ssim": "N/A", "epoch_time_s": elapsed,
               "epoch_time_sec": elapsed, "device": str(device), "data_mode": data_mode}
        history.append(row)
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_val_loss": min(best, val["loss"]),
                 "config": config, "data_mode": row["data_mode"]}
        torch.save(state, last_path)
        if val["loss"] < best:
            best = val["loss"]; patience_left = patience; torch.save(state, best_path)
        else:
            if epoch >= minimum_epochs:
                patience_left -= 1
                if early_stopping_allowed(epoch, minimum_epochs, patience_left): break
    frame = pd.DataFrame(history); history_path = Path(config.get("history", config["history_csv"])); history_path.parent.mkdir(parents=True, exist_ok=True); frame.to_csv(history_path, index=False)
    plot_training_history(history_path, Path(config.get("figures_dir", "artifacts/figures")))
    best_row=frame.loc[frame["val_loss"].astype(float).idxmin()]
    pd.DataFrame([{"best_epoch":int(best_row.epoch),"best_validation_loss":float(best_row.val_loss),"validation_alignment_error_px":float(best_row.validation_alignment_error_px),"epochs_completed":int(frame.epoch.max()),"early_stopping_reason":"patience exhausted" if int(frame.epoch.max()) < int(config["epochs"]) else "maximum epochs reached"}]).to_csv(reports_dir/"training_results.csv",index=False)
    return frame


def plot_training_history(history_path: str | Path, figures_dir: str | Path) -> None:
    frame = pd.read_csv(history_path); figures_dir = Path(figures_dir); figures_dir.mkdir(parents=True, exist_ok=True)
    specs = [("training_loss.png", [("train_loss", "Training loss"), ("val_loss", "Validation loss")], "Loss"),
             ("validation_loss.png", [("val_loss", "Validation loss")], "Validation loss"),
             ("train_val_alignment_error.png", [("mean_alignment_error", "Validation alignment error")], "Alignment error (px)"),
             ("validation_alignment_error.png", [("validation_alignment_error_px", "Validation alignment error")], "Alignment error (px)"),
             ("learning_rate.png", [("learning_rate", "Learning rate")], "Learning rate")]
    for filename, series, ylabel in specs:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for column, label in series: ax.plot(frame["epoch"], frame[column], marker="o", label=label)
        ax.set(xlabel="Epoch", ylabel=ylabel); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(figures_dir / filename, dpi=300); plt.close(fig)
