from __future__ import annotations

import torch


def estimate_local_gradient(
    points: torch.Tensor,
    scalar_field: torch.Tensor,
    k: int,
    sigma: float,
    dist: torch.Tensor | None = None,
) -> torch.Tensor:
    if points.ndim != 2:
        raise ValueError("points must be shaped [N, D].")
    if scalar_field.ndim == 2 and scalar_field.shape[-1] == 1:
        scalar_field = scalar_field[:, 0]
    if scalar_field.ndim != 1:
        raise ValueError("scalar_field must be shaped [N] or [N, 1].")

    num_points, spatial_dim = points.shape
    if num_points == 1:
        return torch.zeros(num_points, spatial_dim, device=points.device, dtype=points.dtype)

    if dist is None:
        dist = torch.cdist(points, points)
    masked_dist = dist + torch.eye(num_points, device=points.device, dtype=points.dtype) * 1e9
    k = max(1, min(k, num_points - 1))
    neighbor_dist, neighbor_idx = torch.topk(masked_dist, k=k, largest=False, dim=-1)

    gradients = []
    eye = torch.eye(spatial_dim, device=points.device, dtype=points.dtype)
    for row in range(num_points):
        idx = neighbor_idx[row]
        delta = points[idx] - points[row : row + 1]
        if sigma <= 0:
            sigma_value = neighbor_dist[row, -1].clamp_min(1e-6)
        else:
            sigma_value = neighbor_dist.new_tensor(float(sigma)).clamp_min(1e-6)
        weights = torch.exp(-(neighbor_dist[row] ** 2) / (2.0 * sigma_value ** 2 + 1e-8))
        diff = scalar_field[idx] - scalar_field[row]

        lhs = delta.transpose(0, 1) @ (delta * weights[:, None]) + 1e-4 * eye
        rhs = delta.transpose(0, 1) @ (diff[:, None] * weights[:, None])
        gradients.append(torch.linalg.solve(lhs, rhs).squeeze(-1))

    return torch.stack(gradients, dim=0)
