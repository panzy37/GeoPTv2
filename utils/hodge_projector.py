from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class HodgeProjector(nn.Module):
    def __init__(
        self,
        anchor_count: int = 128,
        graph_k: int = 8,
        support_k: int = 12,
        interp_k: int = 4,
        bc_weight: float = 1.0,
        gauge_weight: float = 1e-4,
        surface_eps: float = 1e-6,
        interp_chunk_size: int = 16384,
        ls_reg: float = 1e-4,
        solve_reg: float = 1e-6,
    ):
        super().__init__()
        self.anchor_count = anchor_count
        self.graph_k = graph_k
        self.support_k = support_k
        self.interp_k = interp_k
        self.bc_weight = bc_weight
        self.gauge_weight = gauge_weight
        self.surface_eps = surface_eps
        self.interp_chunk_size = interp_chunk_size
        self.ls_reg = ls_reg
        self.solve_reg = solve_reg

    def forward(self, x: torch.Tensor, out: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if x.ndim != 3 or out.ndim != 3:
            raise ValueError("HodgeProjector expects batched tensors.")
        if x.shape[0] != out.shape[0] or x.shape[1] != out.shape[1]:
            raise ValueError("Point features and predictions must share batch and point dimensions.")
        if x.shape[-1] < 7:
            raise ValueError("HodgeProjector expects x[..., :7] = [xyz, sdf, nx, ny, nz].")
        if out.shape[-1] < 4:
            raise ValueError("HodgeProjector expects out[..., :4] = [p, Ux, Uy, Uz].")

        projected = out.clone()
        batch_stats = []
        for batch_id in range(x.shape[0]):
            projected_velocity, stats = self._project_sample(x[batch_id, :, :7], out[batch_id, :, 1:4])
            projected[batch_id, :, 1:4] = projected_velocity
            batch_stats.append(stats)

        merged_stats = {}
        for key in batch_stats[0].keys():
            merged_stats[key] = torch.stack([stats[key] for stats in batch_stats]).mean()
        return projected, merged_stats

    def _project_sample(self, point_features: torch.Tensor, velocity: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        coords = point_features[:, :3]
        sdf = point_features[:, 3]
        normals = point_features[:, 4:7]
        surface_mask = sdf.abs() <= self.surface_eps

        anchor_idx = self._select_anchor_indices(coords, surface_mask)
        anchor_coords = coords[anchor_idx]
        anchor_velocity = velocity[anchor_idx]
        anchor_normals = normals[anchor_idx]
        anchor_surface_mask = surface_mask[anchor_idx]
        anchor_volume_mask = ~anchor_surface_mask
        if not anchor_volume_mask.any():
            anchor_volume_mask = torch.ones_like(anchor_surface_mask)

        dist_anchor = torch.cdist(anchor_coords, anchor_coords)
        weights = self._build_graph_weights(dist_anchor, self.graph_k)
        laplacian = torch.diag(weights.sum(dim=-1)) - weights
        grad_x, grad_y, grad_z = self._build_gradient_operator(anchor_coords, dist_anchor, self.support_k)

        raw_div = grad_x @ anchor_velocity[:, 0] + grad_y @ anchor_velocity[:, 1] + grad_z @ anchor_velocity[:, 2]
        psi = self._solve_potential(
            laplacian=laplacian,
            grad_x=grad_x,
            grad_y=grad_y,
            grad_z=grad_z,
            normals=anchor_normals,
            wall_mask=anchor_surface_mask,
            volume_mask=anchor_volume_mask,
            raw_velocity=anchor_velocity,
            raw_div=raw_div,
        )

        grad_psi_anchor = torch.stack(
            [
                grad_x @ psi,
                grad_y @ psi,
                grad_z @ psi,
            ],
            dim=-1,
        )

        grad_psi = self._interpolate_anchor_field(coords, anchor_coords, grad_psi_anchor)
        projected_velocity = velocity - grad_psi

        projected_anchor_velocity = anchor_velocity - grad_psi_anchor
        projected_div = (
            grad_x @ projected_anchor_velocity[:, 0]
            + grad_y @ projected_anchor_velocity[:, 1]
            + grad_z @ projected_anchor_velocity[:, 2]
        )
        raw_div_eval = raw_div[anchor_volume_mask]
        projected_div_eval = projected_div[anchor_volume_mask]

        raw_wall_flux = self._wall_flux(velocity, normals, surface_mask)
        projected_wall_flux = self._wall_flux(projected_velocity, normals, surface_mask)

        stats = {
            "raw_div_l2": raw_div_eval.pow(2).mean(),
            "proj_div_l2": projected_div_eval.pow(2).mean(),
            "raw_wall_flux": raw_wall_flux,
            "proj_wall_flux": projected_wall_flux,
        }
        return projected_velocity, stats

    def _select_anchor_indices(self, coords: torch.Tensor, surface_mask: torch.Tensor) -> torch.Tensor:
        num_points = coords.shape[0]
        if num_points <= self.anchor_count:
            return torch.arange(num_points, device=coords.device)

        voxel_size = self._estimate_voxel_size(coords)
        minimum = coords.min(dim=0).values
        bins = torch.floor((coords - minimum) / voxel_size).long()
        bin_max = bins.max(dim=0).values + 1
        key = bins[:, 0] + bin_max[0] * (bins[:, 1] + bin_max[1] * bins[:, 2])
        order = torch.argsort(key)
        sorted_key = key[order]
        keep_mask = torch.ones_like(sorted_key, dtype=torch.bool)
        keep_mask[1:] = sorted_key[1:] != sorted_key[:-1]
        anchor_idx = order[keep_mask]

        if anchor_idx.numel() > self.anchor_count:
            anchor_idx = self._linspace_take(anchor_idx, self.anchor_count)
        elif anchor_idx.numel() < self.anchor_count:
            remaining_mask = torch.ones(num_points, device=coords.device, dtype=torch.bool)
            remaining_mask[anchor_idx] = False
            remaining_idx = torch.arange(num_points, device=coords.device)[remaining_mask]
            extra = self._linspace_take(remaining_idx, self.anchor_count - anchor_idx.numel())
            anchor_idx = torch.cat([anchor_idx, extra], dim=0)

        if surface_mask.any():
            selected_surface = surface_mask[anchor_idx].sum().item()
            if selected_surface == 0:
                surface_idx = torch.where(surface_mask)[0]
                surface_take = self._linspace_take(surface_idx, min(max(4, self.anchor_count // 8), surface_idx.numel()))
                merged = torch.cat([surface_take, anchor_idx], dim=0)
                anchor_idx = self._unique_preserve_order(merged)[: self.anchor_count]
                if anchor_idx.numel() < self.anchor_count:
                    remaining_mask = torch.ones(num_points, device=coords.device, dtype=torch.bool)
                    remaining_mask[anchor_idx] = False
                    remaining_idx = torch.arange(num_points, device=coords.device)[remaining_mask]
                    extra = self._linspace_take(remaining_idx, self.anchor_count - anchor_idx.numel())
                    anchor_idx = torch.cat([anchor_idx, extra], dim=0)

        return anchor_idx

    def _estimate_voxel_size(self, coords: torch.Tensor) -> torch.Tensor:
        extent = coords.max(dim=0).values - coords.min(dim=0).values
        extent = extent.clamp_min(1e-3)
        volume = extent.prod()
        return (volume / float(self.anchor_count)).pow(1.0 / 3.0).clamp_min(1e-3)

    def _build_graph_weights(self, dist: torch.Tensor, graph_k: int) -> torch.Tensor:
        num_points = dist.shape[0]
        if num_points == 1:
            return torch.zeros_like(dist)

        graph_k = max(1, min(graph_k, num_points - 1))
        dist = dist + torch.eye(num_points, device=dist.device, dtype=dist.dtype) * 1e9
        values, indices = torch.topk(dist, k=graph_k, largest=False, dim=-1)
        sigma = values[:, -1:].clamp_min(1e-6)
        local_weights = torch.exp(-(values ** 2) / (sigma ** 2 + 1e-8))
        weights = torch.zeros_like(dist)
        weights.scatter_(1, indices, local_weights)
        weights = 0.5 * (weights + weights.transpose(0, 1))
        weights.fill_diagonal_(0.0)
        return weights

    def _build_gradient_operator(
        self,
        anchor_coords: torch.Tensor,
        dist_anchor: torch.Tensor,
        support_k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_points = anchor_coords.shape[0]
        grad_x = torch.zeros(num_points, num_points, device=anchor_coords.device, dtype=anchor_coords.dtype)
        grad_y = torch.zeros_like(grad_x)
        grad_z = torch.zeros_like(grad_x)

        if num_points == 1:
            return grad_x, grad_y, grad_z

        support_k = max(1, min(support_k, num_points - 1))
        dist = dist_anchor + torch.eye(num_points, device=anchor_coords.device, dtype=anchor_coords.dtype) * 1e9
        neighbor_dist, neighbor_idx = torch.topk(dist, k=support_k, largest=False, dim=-1)
        eye3 = torch.eye(3, device=anchor_coords.device, dtype=anchor_coords.dtype)

        for row in range(num_points):
            idx = neighbor_idx[row]
            delta = anchor_coords[idx] - anchor_coords[row : row + 1]
            sigma = neighbor_dist[row, -1].clamp_min(1e-6)
            weights = torch.exp(-(neighbor_dist[row] ** 2) / (sigma ** 2 + 1e-8))

            ata = delta.transpose(0, 1) @ (delta * weights[:, None]) + self.ls_reg * eye3
            atw = delta.transpose(0, 1) * weights.unsqueeze(0)
            coeff = torch.linalg.solve(ata, atw)

            grad_x[row, idx] = coeff[0]
            grad_y[row, idx] = coeff[1]
            grad_z[row, idx] = coeff[2]
            grad_x[row, row] = -coeff[0].sum()
            grad_y[row, row] = -coeff[1].sum()
            grad_z[row, row] = -coeff[2].sum()

        return grad_x, grad_y, grad_z

    def _solve_potential(
        self,
        laplacian: torch.Tensor,
        grad_x: torch.Tensor,
        grad_y: torch.Tensor,
        grad_z: torch.Tensor,
        normals: torch.Tensor,
        wall_mask: torch.Tensor,
        volume_mask: torch.Tensor,
        raw_velocity: torch.Tensor,
        raw_div: torch.Tensor,
    ) -> torch.Tensor:
        # The graph Laplacian is positive semidefinite and approximates -Delta,
        # so the discrete Poisson target needs a sign flip to match Delta psi = div u.
        rows = [laplacian[volume_mask]]
        rhs = [-raw_div[volume_mask]]

        if wall_mask.any() and self.bc_weight > 0:
            grad_normal = (
                normals[wall_mask, 0:1] * grad_x[wall_mask]
                + normals[wall_mask, 1:2] * grad_y[wall_mask]
                + normals[wall_mask, 2:3] * grad_z[wall_mask]
            )
            normal_velocity = (raw_velocity[wall_mask] * normals[wall_mask]).sum(dim=-1)
            rows.append(grad_normal * self.bc_weight ** 0.5)
            rhs.append(normal_velocity * self.bc_weight ** 0.5)

        if self.gauge_weight > 0:
            gauge_row = torch.ones(1, laplacian.shape[1], device=laplacian.device, dtype=laplacian.dtype)
            rows.append(gauge_row * self.gauge_weight ** 0.5)
            rhs.append(torch.zeros(1, device=laplacian.device, dtype=laplacian.dtype))

        system = torch.cat(rows, dim=0)
        target = torch.cat(rhs, dim=0)
        gram = system.transpose(0, 1) @ system
        gram = gram + self.solve_reg * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        vector = system.transpose(0, 1) @ target
        return torch.linalg.solve(gram, vector)

    def _interpolate_anchor_field(
        self,
        coords: torch.Tensor,
        anchor_coords: torch.Tensor,
        anchor_field: torch.Tensor,
    ) -> torch.Tensor:
        num_points = coords.shape[0]
        outputs = []
        interp_k = max(1, min(self.interp_k, anchor_coords.shape[0]))

        for start in range(0, num_points, self.interp_chunk_size):
            stop = min(start + self.interp_chunk_size, num_points)
            query = coords[start:stop]
            dist = torch.cdist(query, anchor_coords)
            values, indices = torch.topk(dist, k=interp_k, largest=False, dim=-1)
            sigma = values[:, -1:].clamp_min(1e-6)
            weights = torch.exp(-(values ** 2) / (sigma ** 2 + 1e-8))
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            sampled = anchor_field[indices]
            outputs.append((sampled * weights.unsqueeze(-1)).sum(dim=1))

        return torch.cat(outputs, dim=0)

    def _wall_flux(self, velocity: torch.Tensor, normals: torch.Tensor, surface_mask: torch.Tensor) -> torch.Tensor:
        if not surface_mask.any():
            return velocity.new_tensor(0.0)
        wall_velocity = (velocity[surface_mask] * normals[surface_mask]).sum(dim=-1)
        return wall_velocity.abs().mean()

    def _linspace_take(self, indices: torch.Tensor, count: int) -> torch.Tensor:
        if count <= 0 or indices.numel() == 0:
            return indices[:0]
        if count >= indices.numel():
            return indices
        take = torch.linspace(0, indices.numel() - 1, steps=count, device=indices.device).long()
        return indices[take]

    def _unique_preserve_order(self, values: torch.Tensor) -> torch.Tensor:
        unique = []
        seen = set()
        for value in values.detach().cpu().tolist():
            if value in seen:
                continue
            seen.add(value)
            unique.append(value)
        return torch.tensor(unique, device=values.device, dtype=values.dtype)
