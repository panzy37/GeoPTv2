from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from utils.graph_build import build_knn_graph, select_subsample_indices
from utils.local_grad import estimate_local_gradient
from utils.prompt_fields import canonicalize_dynamics


class WeakFormRegularizer(nn.Module):
    def __init__(
        self,
        dynamics: str,
        mode: str = "continuity",
        k: int = 8,
        subsample: int = 512,
        sigma: float = 0.0,
        nu: float = 1e-3,
        momentum_weight: float = 1.0,
        momentum_normalize: bool = True,
        volume_only: bool = True,
        surface_eps: float = 1e-6,
    ):
        super().__init__()
        self.dynamics = canonicalize_dynamics(dynamics)
        self.mode = mode
        self.k = k
        self.subsample = subsample
        self.sigma = sigma
        self.nu = nu
        self.momentum_weight = momentum_weight
        self.momentum_normalize = momentum_normalize
        self.volume_only = volume_only
        self.surface_eps = surface_eps

    def forward(self, x: torch.Tensor, out: torch.Tensor, momentum_factor: float = 1.0) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if out.shape[-1] < 4:
            zero = out.new_tensor(0.0)
            return zero, {"weak_continuity": zero, "weak_momentum": zero}

        weak_loss = out.new_tensor(0.0)
        continuity_meter = out.new_tensor(0.0)
        momentum_meter = out.new_tensor(0.0)

        for batch_idx in range(x.shape[0]):
            sample_loss, sample_cont, sample_mom = self._sample_loss(
                x[batch_idx],
                out[batch_idx],
                momentum_factor=momentum_factor,
            )
            weak_loss = weak_loss + sample_loss
            continuity_meter = continuity_meter + sample_cont
            momentum_meter = momentum_meter + sample_mom

        batch_size = float(max(1, x.shape[0]))
        weak_loss = weak_loss / batch_size
        stats = {
            "weak_continuity": continuity_meter / batch_size,
            "weak_momentum": momentum_meter / batch_size,
        }
        return weak_loss, stats

    def _sample_loss(
        self,
        sample_x: torch.Tensor,
        sample_out: torch.Tensor,
        momentum_factor: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coords = sample_x[:, :3]
        velocity = sample_out[:, 1:4]
        pressure = sample_out[:, 0]
        mask = self._volume_mask(sample_x, coords)
        coords = coords[mask]
        velocity = velocity[mask]
        pressure = pressure[mask]

        if coords.shape[0] <= max(8, self.k + 1):
            zero = sample_out.new_tensor(0.0)
            return zero, zero, zero

        sub_idx = select_subsample_indices(coords.shape[0], self.subsample, coords.device)
        sub_coords = coords[sub_idx]
        sub_velocity = velocity[sub_idx]
        sub_pressure = pressure[sub_idx]

        dist, _, laplacian = build_knn_graph(sub_coords, self.k, self.sigma)
        grad_ux = estimate_local_gradient(sub_coords, sub_velocity[:, 0], self.k, self.sigma, dist=dist)
        grad_uy = estimate_local_gradient(sub_coords, sub_velocity[:, 1], self.k, self.sigma, dist=dist)
        grad_uz = estimate_local_gradient(sub_coords, sub_velocity[:, 2], self.k, self.sigma, dist=dist)

        divergence = grad_ux[:, 0] + grad_uy[:, 1] + grad_uz[:, 2]
        continuity_loss = divergence.pow(2).mean()

        if self.mode == "continuity":
            return continuity_loss, continuity_loss.detach(), continuity_loss.new_tensor(0.0)

        if self.mode != "continuity_momentum":
            raise ValueError(f"Unsupported weak_form_mode: {self.mode}")

        grad_p = estimate_local_gradient(sub_coords, sub_pressure, self.k, self.sigma, dist=dist)
        conv_x = (sub_velocity * grad_ux).sum(dim=-1)
        conv_y = (sub_velocity * grad_uy).sum(dim=-1)
        conv_z = (sub_velocity * grad_uz).sum(dim=-1)
        convection = torch.stack([conv_x, conv_y, conv_z], dim=-1)

        # Graph Laplacian is used as a mesh-free diffusion proxy for the weak momentum term.
        lap_u = torch.stack(
            [
                laplacian @ sub_velocity[:, 0],
                laplacian @ sub_velocity[:, 1],
                laplacian @ sub_velocity[:, 2],
            ],
            dim=-1,
        )
        if self.momentum_normalize:
            convection = convection / convection.abs().mean().detach().clamp_min(1e-6)
            grad_p = grad_p / grad_p.abs().mean().detach().clamp_min(1e-6)
            lap_u = lap_u / lap_u.abs().mean().detach().clamp_min(1e-6)

        momentum_residual = convection + grad_p + self.nu * lap_u
        momentum_loss = momentum_residual.pow(2).sum(dim=-1).mean()

        momentum_factor = float(max(0.0, min(1.0, momentum_factor)))
        total_loss = continuity_loss + self.momentum_weight * momentum_factor * momentum_loss
        return total_loss, continuity_loss.detach(), momentum_loss.detach()

    def _volume_mask(self, sample_x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        if not self.volume_only:
            return torch.ones(coords.shape[0], device=coords.device, dtype=torch.bool)
        if sample_x.shape[-1] < 4:
            return torch.ones(coords.shape[0], device=coords.device, dtype=torch.bool)

        sdf = sample_x[:, 3]
        mask = sdf.abs() > self.surface_eps
        if mask.sum().item() <= max(8, self.k + 1):
            return torch.ones(coords.shape[0], device=coords.device, dtype=torch.bool)
        return mask
