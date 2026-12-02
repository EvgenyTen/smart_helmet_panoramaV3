from __future__ import annotations

import warnings
from pathlib import Path

import cv2
import numpy as np


class LoFTRMatcher:
    """Optional Kornia LoFTR adapter. Weights are never downloaded silently."""

    def __init__(self, pretrained: str = "outdoor", device: str = "cpu", allow_download: bool = False,
                 max_long_edge: int = 480):
        try:
            import torch
            import kornia.feature as KF
        except ImportError as exc:
            raise RuntimeError("LoFTR requires optional dependency kornia") from exc
        self.torch = torch; self.device = torch.device(device); self.max_long_edge = int(max_long_edge)
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / f"loftr_{pretrained}.ckpt"
        if not checkpoint.exists() and not allow_download:
            raise RuntimeError(f"LoFTR {pretrained} weights are not cached. Run scripts/download_pretrained_weights.py explicitly.")
        try:
            self.model = KF.LoFTR(pretrained=pretrained).to(self.device).eval()
        except Exception as exc:
            raise RuntimeError(f"LoFTR pretrained weights are unavailable: {exc}") from exc

    def match(self, image_a: np.ndarray, image_b: np.ndarray) -> dict:
        torch = self.torch
        original_a=image_a.shape[:2]; original_b=image_b.shape[:2]
        def bounded(image):
            scale=min(1.0,self.max_long_edge/max(image.shape[:2])); h=max(8,int(image.shape[0]*scale)//8*8); w=max(8,int(image.shape[1]*scale)//8*8)
            return cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA) if (h,w)!=image.shape[:2] else image
        image_a=bounded(image_a); image_b=bounded(image_b)
        def tensor(image):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            return torch.from_numpy(gray).float()[None, None].to(self.device) / 255.0
        with torch.inference_mode():
            output = self.model({"image0": tensor(image_a), "image1": tensor(image_b)})
        points_a=output["keypoints0"].cpu().numpy().astype(np.float32); points_b=output["keypoints1"].cpu().numpy().astype(np.float32)
        if len(points_a): points_a*=np.array([original_a[1]/image_a.shape[1],original_a[0]/image_a.shape[0]],np.float32); points_b*=np.array([original_b[1]/image_b.shape[1],original_b[0]/image_b.shape[0]],np.float32)
        return {"points_a": points_a,
                "points_b": points_b,
                "confidence": output["confidence"].cpu().numpy().astype(np.float32)}


class AvailableAIMatcher:
    """Uses LoFTR only when locally available; exposes an explicit unavailable state."""
    def __init__(self, device: str = "cpu", pretrained: str = "outdoor", allow_download: bool = False):
        self.available = False; self.reason = ""
        try:
            self.matcher = LoFTRMatcher(pretrained=pretrained, device=device, allow_download=allow_download)
            self.available = True
        except RuntimeError as exc:
            self.reason = str(exc); self.matcher = None
            warnings.warn(self.reason, RuntimeWarning)

    def match(self, image_a: np.ndarray, image_b: np.ndarray) -> dict:
        if not self.available:
            raise RuntimeError(f"AI matcher unavailable: {self.reason}")
        return self.matcher.match(image_a, image_b)
