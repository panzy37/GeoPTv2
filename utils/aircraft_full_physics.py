from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.full_physics_common import normalized_residual_loss
from utils.graph_build import build_knn_graph, select_subsample_indices
from utils.local_grad import estimate_local_gradient


def build_aircraft_full_state(
    raw_state: torch.Tensor,
    rho_floor: float = 1e-3,
    temp_floor: float = 1e-3,
) -> torch.Tensor:
    if raw_state.shape[-1] < 14:
        raise ValueError(
            "AirCraft full-physics mode expects raw_state[..., :14] = "
            "[obs6, rho, ux, uy, uz, p, T, k, omega]."
        )
    obs = raw_state[:, :, :6]
    rho = F.softplus(raw_state[:, :, 6:7]) + rho_floor
    velocity = raw_state[:, :, 7:10]
    pressure = raw_state[:, :, 10:11]
    temperature = F.softplus(raw_state[:, :, 11:12]) + temp_floor
    k_field = F.softplus(raw_state[:, :, 12:13])
    omega_field = F.softplus(raw_state[:, :, 13:14]) + 1e-4
    return torch.cat([obs, rho, velocity, pressure, temperature, k_field, omega_field], dim=-1)


def project_aircraft_observation(
    full_state: torch.Tensor,
    surface_x: torch.Tensor,
    mode: str = "identity6",
) -> torch.Tensor:
    if full_state.shape[-1] < 14:
        raise ValueError("AirCraft observation projection expects full_state[..., :14].")
    if mode == "identity6":
        return full_state[:, :, :6]
    if mode != "force_moment6":
        raise ValueError(f"Unsupported AirCraft full observation mode: {mode}")

    coords = surface_x[:, :, :3]
    normals = F.normalize(surface_x[:, :, 4:7], dim=-1, eps=1e-6)
    center = coords.mean(dim=1, keepdim=True)
    arm = coords - center
    pressure = full_state[:, :, 10:11]
    velocity = full_state[:, :, 7:10]
    normal_force = -pressure * normals
    shear = velocity - (velocity * normals).sum(dim=-1, keepdim=True) * normals
    surface_force = normal_force + shear
    moment = torch.cross(arm, surface_force, dim=-1)
    return torch.cat([surface_force, moment], dim=-1)


class AirCraftFullPhysicsLoss(nn.Module):
    """
    AirCraft markdown-aligned narrow-band compressible full-state loss.

    Because the 6 observed channels are not semantically documented in the current
    public repo, the observation projection is configurable:
    - identity6: supervise explicit observation channels
    - force_moment6: derive 6 channels from latent fluid state
    """

    def __init__(
        self,
        k: int = 8,
        subsample: int = 4096,
        sigma: float = 0.0,
        continuity_weight: float = 1e-3,
        momentum_weight: float = 1e-4,
        energy_weight: float = 1e-4,
        eos_weight: float = 1e-4,
        wall_weight: float = 1e-2,
        farfield_weight: float = 1e-3,
        farfield_margin_ratio: float = 0.08,
        gamma: float = 1.4,
        gas_constant: float = 1.0,
        mu_laminar: float = 1e-3,
        prandtl: float = 0.72,
        rho_inf: float = 1.0,
        temp_inf: float = 1.0,
        p_inf: float = 0.0,
        freestream_speed_scale: float = 1.0,
    ):
        super().__init__()
        self.k = int(k)
        self.subsample = int(subsample)
        self.sigma = float(sigma)
        self.continuity_weight = float(continuity_weight)
        self.momentum_weight = float(momentum_weight)
        self.energy_weight = float(energy_weight)
        self.eos_weight = float(eos_weight)
        self.wall_weight = float(wall_weight)
        self.farfield_weight = float(farfield_weight)
        self.farfield_margin_ratio = float(farfield_margin_ratio)
        self.gamma = float(gamma)
        self.gas_constant = float(gas_constant)
        self.mu_laminar = float(mu_laminar)
        self.prandtl = float(prandtl)
        self.rho_inf = float(rho_inf)
        self.temp_inf = float(temp_inf)
        self.p_inf = float(p_inf)
        self.freestream_speed_scale = float(freestream_speed_scale)
        self.mu_t_max = 5.0

    def forward(
        self,
        surface_x: torch.Tensor,
        surface_state: torch.Tensor,
        band_x: torch.Tensor,
        band_state: torch.Tensor,
        cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zero = surface_state.new_tensor(0.0)
        meters = {
            "aircraft_full_continuity": zero,
            "aircraft_full_momentum": zero,
            "aircraft_full_energy": zero,
            "aircraft_full_eos": zero,
            "aircraft_full_wall": zero,
            "aircraft_full_farfield": zero,
            "aircraft_full_total": zero,
        }
        total = zero
        batch_size = max(1, surface_x.shape[0])
        for b in range(surface_x.shape[0]):
            sample_loss, sample_stats = self._sample_loss(
                surface_x[b],
                surface_state[b],
                band_x[b],
                band_state[b],
                cond[b],
            )
            total = total + sample_loss
            for key in meters:
                meters[key] = meters[key] + sample_stats[key]
        stats = {key: value / float(batch_size) for key, value in meters.items()}
        return total / float(batch_size), stats

    def _sample_loss(
        self,
        surface_x: torch.Tensor,
        surface_state: torch.Tensor,
        band_x: torch.Tensor,
        band_state: torch.Tensor,
        cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        coords = band_x[:, :3]
        rho = band_state[:, 6]
        velocity = band_state[:, 7:10]
        pressure = band_state[:, 10]
        temperature = band_state[:, 11]
        k_field = band_state[:, 12]
        omega_field = band_state[:, 13]

        sub_idx = select_subsample_indices(coords.shape[0], self.subsample, coords.device)
        sub_coords = coords[sub_idx]
        sub_rho = rho[sub_idx]
        sub_velocity = velocity[sub_idx]
        sub_pressure = pressure[sub_idx]
        sub_temperature = temperature[sub_idx]
        sub_k = k_field[sub_idx]
        sub_omega = omega_field[sub_idx]

        dist, _, laplacian = build_knn_graph(sub_coords, self.k, self.sigma)
        grad_rho = estimate_local_gradient(sub_coords, sub_rho, self.k, self.sigma, dist=dist)
        grad_ux = estimate_local_gradient(sub_coords, sub_velocity[:, 0], self.k, self.sigma, dist=dist)
        grad_uy = estimate_local_gradient(sub_coords, sub_velocity[:, 1], self.k, self.sigma, dist=dist)
        grad_uz = estimate_local_gradient(sub_coords, sub_velocity[:, 2], self.k, self.sigma, dist=dist)
        grad_p = estimate_local_gradient(sub_coords, sub_pressure, self.k, self.sigma, dist=dist)
        grad_t = estimate_local_gradient(sub_coords, sub_temperature, self.k, self.sigma, dist=dist)

        divergence = grad_ux[:, 0] + grad_uy[:, 1] + grad_uz[:, 2]
        continuity = (sub_velocity * grad_rho).sum(dim=-1) + sub_rho * divergence
        continuity_loss = continuity.pow(2).mean()

        mu_t = torch.clamp(sub_rho * sub_k / sub_omega.clamp_min(1e-4), max=self.mu_t_max)
        mu_eff = self.mu_laminar + mu_t
        conv = torch.stack(
            [
                (sub_velocity * grad_ux).sum(dim=-1),
                (sub_velocity * grad_uy).sum(dim=-1),
                (sub_velocity * grad_uz).sum(dim=-1),
            ],
            dim=-1,
        )
        lap_u = torch.stack(
            [
                laplacian @ sub_velocity[:, 0],
                laplacian @ sub_velocity[:, 1],
                laplacian @ sub_velocity[:, 2],
            ],
            dim=-1,
        )
        momentum_residual = sub_rho[:, None] * conv + grad_p - mu_eff[:, None] * lap_u
        momentum_loss = normalized_residual_loss(momentum_residual)

        lap_t = laplacian @ sub_temperature
        kappa_eff = mu_eff / max(self.prandtl, 1e-4)
        energy_residual = sub_rho * (sub_velocity * grad_t).sum(dim=-1) - kappa_eff * lap_t
        energy_loss = normalized_residual_loss(energy_residual[:, None])

        eos_residual = sub_pressure - sub_rho * self.gas_constant * sub_temperature
        eos_loss = normalized_residual_loss(eos_residual[:, None])

        normals = F.normalize(surface_x[:, 4:7], dim=-1, eps=1e-6)
        wall_velocity = surface_state[:, 7:10]
        wall_normal = (wall_velocity * normals).sum(dim=-1, keepdim=True)
        wall_tangent = wall_velocity - wall_normal * normals
        wall_loss = wall_normal.pow(2).mean() + wall_tangent.pow(2).sum(dim=-1).mean()

        farfield_mask = self._farfield_mask(sub_coords)
        mach, aoa, beta = self._parse_cond(cond, surface_x.device, surface_x.dtype)
        target_dir = self._direction_from_angles(aoa, beta, device=sub_coords.device, dtype=sub_coords.dtype)
        target_velocity = self.freestream_speed_scale * mach * target_dir[None, :]
        farfield_loss = sub_velocity.new_tensor(0.0)
        if farfield_mask.any():
            farfield_loss = (
                (sub_velocity[farfield_mask] - target_velocity).pow(2).mean()
                + (sub_rho[farfield_mask] - self.rho_inf).pow(2).mean()
                + (sub_temperature[farfield_mask] - self.temp_inf).pow(2).mean()
                + (sub_pressure[farfield_mask] - self.p_inf).pow(2).mean()
            )

        total = (
            self.continuity_weight * continuity_loss
            + self.momentum_weight * momentum_loss
            + self.energy_weight * energy_loss
            + self.eos_weight * eos_loss
            + self.wall_weight * wall_loss
            + self.farfield_weight * farfield_loss
        )
        stats = {
            "aircraft_full_continuity": continuity_loss.detach(),
            "aircraft_full_momentum": momentum_loss.detach(),
            "aircraft_full_energy": energy_loss.detach(),
            "aircraft_full_eos": eos_loss.detach(),
            "aircraft_full_wall": wall_loss.detach(),
            "aircraft_full_farfield": farfield_loss.detach(),
            "aircraft_full_total": total.detach(),
        }
        return total, stats

    def _farfield_mask(self, coords: torch.Tensor) -> torch.Tensor:
        coord_min = coords.min(dim=0).values
        coord_max = coords.max(dim=0).values
        extent = (coord_max - coord_min).clamp_min(1e-6)
        margin = self.farfield_margin_ratio * extent
        lower = coords <= (coord_min[None, :] + margin[None, :])
        upper = coords >= (coord_max[None, :] - margin[None, :])
        return (lower | upper).any(dim=-1)

    @staticmethod
    def _parse_cond(cond: torch.Tensor, device, dtype):
        cond_flat = cond.reshape(-1)
        mach = cond_flat[0].to(device=device, dtype=dtype)
        aoa = cond_flat[1].to(device=device, dtype=dtype)
        beta = cond_flat[2].to(device=device, dtype=dtype)
        return mach, aoa, beta

    @staticmethod
    def _direction_from_angles(aoa: torch.Tensor, beta: torch.Tensor, device, dtype) -> torch.Tensor:
        return torch.stack(
            [
                torch.cos(aoa) * torch.cos(beta),
                torch.sin(aoa),
                torch.cos(aoa) * torch.sin(beta),
            ],
            dim=0,
        ).to(device=device, dtype=dtype)
