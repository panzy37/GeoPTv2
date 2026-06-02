from __future__ import annotations

from typing import Tuple

import torch


def select_subsample_indices(num_points: int, subsample: int, device: torch.device) -> torch.Tensor:
    if subsample is None or subsample <= 0 or subsample >= num_points:
        return torch.arange(num_points, device=device)
    return torch.linspace(0, num_points - 1, steps=subsample, device=device).long()


def build_knn_graph(points: torch.Tensor, k: int, sigma: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if points.ndim != 2:
        raise ValueError("points must be a 2D tensor shaped [N, D].")

    num_points = points.shape[0]
    dist = torch.cdist(points, points)
    weights = torch.zeros_like(dist)
    if num_points == 1:
        laplacian = torch.zeros_like(dist)
        return dist, weights, laplacian

    k = max(1, min(k, num_points - 1))
    masked_dist = dist + torch.eye(num_points, device=points.device, dtype=points.dtype) * 1e9
    values, indices = torch.topk(masked_dist, k=k, largest=False, dim=-1)

    if sigma <= 0:
        sigma_value = values[:, -1:].clamp_min(1e-6)
    else:
        sigma_value = torch.full_like(values[:, :1], float(sigma)).clamp_min(1e-6)

    local_weights = torch.exp(-(values ** 2) / (2.0 * sigma_value ** 2 + 1e-8))
    weights.scatter_(1, indices, local_weights)
    weights = 0.5 * (weights + weights.transpose(0, 1))
    weights.fill_diagonal_(0.0)

    degree = weights.sum(dim=-1)
    laplacian = torch.diag(degree) - weights
    return dist, weights, laplacian
