from __future__ import annotations

from typing import Iterable, List

import torch
import torch.nn.functional as F


def parse_float_list(value, default: Iterable[float]) -> List[float]:
    if value is None:
        return [float(v) for v in default]
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if not parts:
        return [float(v) for v in default]
    return [float(part) for part in parts]


def build_surface_band_points(surface_x: torch.Tensor, offsets: Iterable[float]) -> torch.Tensor:
    """
    Build narrow-band points by extruding surface points along their normals.

    Input:
      surface_x: [B, N, 7] or [N, 7] with layout [x, y, z, scalar, nx, ny, nz]

    Output:
      band_x: [B, M*N, 7] or [M*N, 7]
    """
    squeeze = False
    if surface_x.ndim == 2:
        surface_x = surface_x.unsqueeze(0)
        squeeze = True

    coords = surface_x[:, :, :3]
    normals = F.normalize(surface_x[:, :, 4:7], dim=-1, eps=1e-6)
    band = []
    for delta in offsets:
        delta = float(delta)
        band_x = surface_x.clone()
        band_x[:, :, :3] = coords + delta * normals
        band.append(band_x)
    band_x = torch.cat(band, dim=1)
    if squeeze:
        return band_x[0]
    return band_x


def normalized_residual_loss(residual: torch.Tensor) -> torch.Tensor:
    scale = residual.abs().mean().detach().clamp_min(1e-6)
    return (residual / scale).pow(2).mean()


def quantile_mask(values: torch.Tensor, quantile: float, largest: bool = True) -> torch.Tensor:
    if values.numel() == 0:
        return torch.zeros_like(values, dtype=torch.bool)
    q = float(quantile)
    q = max(0.0, min(1.0, q))
    threshold = torch.quantile(values, q)
    if largest:
        return values >= threshold
    return values <= threshold
