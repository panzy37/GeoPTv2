from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DTCHullPhysicsRegularizer(nn.Module):
    """
    Lightweight DTCHull-only physics regularizer.

    The module stays intentionally weak and data-aligned:
    - wall boundary term: encourage no-penetration on hull surface points
    - global proxy term: match coarse pressure / velocity statistics to targets

    Expected inputs:
    - x:   [B, N, >=7] with x[..., :7] = [x, y, z, sdf, nx, ny, nz]
    - out: [B, N, 4]   with out[..., 0] = pressure, out[..., 1:4] = velocity
    - y:   [B, N, 4]   same layout as out
    """

    def __init__(
        self,
        surface_eps: float = 1e-6,
        wall_weight: float = 5e-3,
        global_weight: float = 1e-3,
        min_points: int = 32,
    ):
        super().__init__()
        self.surface_eps = float(surface_eps)
        self.wall_weight = float(wall_weight)
        self.global_weight = float(global_weight)
        self.min_points = int(min_points)

    def forward(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zero = out.new_tensor(0.0)
        stats = {
            "dtchull_wall_bc": zero,
            "dtchull_global_proxy": zero,
            "dtchull_wall_flux": zero,
            "dtchull_phys_total": zero,
        }

        if x.shape[-1] < 7 or out.shape[-1] < 4 or y is None or y.shape[-1] < 4:
            return zero, stats

        total_loss = zero
        wall_bc_meter = zero
        global_meter = zero
        wall_flux_meter = zero

        for batch_idx in range(x.shape[0]):
            sample_loss, sample_stats = self._sample_loss(
                sample_x=x[batch_idx],
                sample_out=out[batch_idx],
                sample_y=y[batch_idx],
            )
            total_loss = total_loss + sample_loss
            wall_bc_meter = wall_bc_meter + sample_stats["dtchull_wall_bc"]
            global_meter = global_meter + sample_stats["dtchull_global_proxy"]
            wall_flux_meter = wall_flux_meter + sample_stats["dtchull_wall_flux"]

        batch_size = float(max(1, x.shape[0]))
        stats = {
            "dtchull_wall_bc": wall_bc_meter / batch_size,
            "dtchull_global_proxy": global_meter / batch_size,
            "dtchull_wall_flux": wall_flux_meter / batch_size,
            "dtchull_phys_total": total_loss / batch_size,
        }
        return total_loss / batch_size, stats

    def _sample_loss(
        self,
        sample_x: torch.Tensor,
        sample_out: torch.Tensor,
        sample_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zero = sample_out.new_tensor(0.0)
        sdf = sample_x[:, 3]
        normals = F.normalize(sample_x[:, 4:7], dim=-1, eps=1e-6)
        surface_mask = sdf.abs() <= self.surface_eps
        volume_mask = ~surface_mask

        velocity = sample_out[:, 1:4]
        wall_flux = zero
        wall_loss = zero
        if surface_mask.any():
            wall_normal_velocity = (velocity[surface_mask] * normals[surface_mask]).sum(dim=-1)
            wall_flux = wall_normal_velocity.abs().mean()
            wall_loss = wall_normal_velocity.pow(2).mean()

        global_loss = self._global_proxy_loss(
            sample_out=sample_out,
            sample_y=sample_y,
            surface_mask=surface_mask,
            volume_mask=volume_mask,
        )

        total_loss = self.wall_weight * wall_loss + self.global_weight * global_loss
        stats = {
            "dtchull_wall_bc": wall_loss.detach(),
            "dtchull_global_proxy": global_loss.detach(),
            "dtchull_wall_flux": wall_flux.detach(),
        }
        return total_loss, stats

    def _global_proxy_loss(
        self,
        sample_out: torch.Tensor,
        sample_y: torch.Tensor,
        surface_mask: torch.Tensor,
        volume_mask: torch.Tensor,
    ) -> torch.Tensor:
        terms = []

        pred_p = sample_out[:, 0]
        pred_u = sample_out[:, 1:4]
        tgt_p = sample_y[:, 0]
        tgt_u = sample_y[:, 1:4]

        if surface_mask.sum().item() >= self.min_points:
            pred_surface_p = pred_p[surface_mask]
            tgt_surface_p = tgt_p[surface_mask]
            terms.append(self._relative_stat_loss(pred_surface_p.mean(), tgt_surface_p.mean()))
            terms.append(self._relative_stat_loss(pred_surface_p.std(unbiased=False), tgt_surface_p.std(unbiased=False)))

        if volume_mask.sum().item() >= self.min_points:
            pred_speed = torch.norm(pred_u[volume_mask], dim=-1)
            tgt_speed = torch.norm(tgt_u[volume_mask], dim=-1)
            terms.append(self._relative_stat_loss(pred_speed.mean(), tgt_speed.mean()))
            terms.append(self._relative_stat_loss(self._rms(pred_speed), self._rms(tgt_speed)))

        if not terms:
            return sample_out.new_tensor(0.0)
        return torch.stack(terms).mean()

    @staticmethod
    def _rms(values: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(values.pow(2).mean().clamp_min(1e-12))

    @staticmethod
    def _relative_stat_loss(pred_value: torch.Tensor, target_value: torch.Tensor) -> torch.Tensor:
        scale = target_value.detach().abs().clamp_min(1e-3)
        return ((pred_value - target_value) / scale).pow(2)
