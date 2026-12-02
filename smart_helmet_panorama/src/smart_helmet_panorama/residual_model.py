from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ResidualAlignmentNet(nn.Module):
    """Compact CNN predicting a low-resolution dx/dy control grid."""
    def __init__(self, grid_size: tuple[int, int] = (6, 10), max_displacement: float = 6.0):
        super().__init__(); self.grid_size = grid_size; self.max_displacement = max_displacement
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 24, 5, 2, 2), nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(64, 2, 1)

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> torch.Tensor:
        features = self.encoder(torch.cat([image_a, image_b], dim=1))
        grid = F.adaptive_avg_pool2d(self.head(features), self.grid_size)
        return torch.tanh(grid) * self.max_displacement


def upsample_displacement(grid: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(grid, size=size, mode="bicubic", align_corners=True)


def warp_with_displacement(image: torch.Tensor, displacement_px: torch.Tensor) -> torch.Tensor:
    height, width = image.shape[-2:]
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, height, device=image.device),
                            torch.linspace(-1, 1, width, device=image.device), indexing="ij")
    base = torch.stack([xx, yy], dim=-1)[None].expand(image.shape[0], -1, -1, -1)
    dx = displacement_px[:, 0] * (2 / max(width - 1, 1))
    dy = displacement_px[:, 1] * (2 / max(height - 1, 1))
    grid = base + torch.stack([dx, dy], dim=-1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)


def smoothness_loss(field: torch.Tensor) -> torch.Tensor:
    return (field[:, :, :, 1:] - field[:, :, :, :-1]).abs().mean() + (field[:, :, 1:, :] - field[:, :, :-1, :]).abs().mean()
