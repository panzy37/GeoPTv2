from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.graph_build import build_knn_graph, select_subsample_indices
from utils.local_grad import estimate_local_gradient


DTCHULL_WATERLINE_Y = 0.17428


def project_dtchull_observation(raw_state: torch.Tensor) -> torch.Tensor:
    if raw_state.shape[-1] < 4:
        raise ValueError("DTCHull full-physics projection expects raw_state[..., :4] = [p, ux, uy, uz].")
    return raw_state[:, :, :4]


def build_dtchull_full_state(raw_state: torch.Tensor, observed_state: torch.Tensor) -> torch.Tensor:
    if raw_state.shape[-1] < 7:
        raise ValueError(
            "DTCHull full-physics mode expects raw_state with at least 7 channels: "
            "[p, ux, uy, uz, alpha, k, omega]."
        )
    alpha = torch.sigmoid(raw_state[:, :, 4:5])
    k = F.softplus(raw_state[:, :, 5:6])
    omega = F.softplus(raw_state[:, :, 6:7]) + 1e-4
    return torch.cat([observed_state, alpha, k, omega], dim=-1)


class DTCHullFullPhysicsLoss(nn.Module):
    """
    Strict DTCHull physics loss following the markdown full-state formulation:

        z = (p, u, alpha, k, omega)
        y = Pi(z) = (p, u)

    Terms:
    - continuity:          ||div(u)||^2
    - phase transport:     ||div(alpha u)||^2
    - momentum:            incompressible two-phase momentum residual
    - closure:             k-omega transport surrogate
    - hull BC:             no-slip / no-penetration on sdf ~= 0
    - far-field:           velocity anchor from prompt freestream
    - free-surface:        alpha anchor from prompt-derived phase mask

    The implementation uses the repo's point-cloud kNN + local least squares
    differential operators to instantiate the markdown formulas on large point clouds.
    """

    def __init__(
        self,
        k: int = 8,
        subsample: int = 1024,
        sigma: float = 0.0,
        surface_eps: float = 1e-6,
        continuity_weight: float = 1e-3,
        alpha_transport_weight: float = 1e-3,
        momentum_weight: float = 1e-4,
        komega_weight: float = 1e-4,
        bc_weight: float = 1e-2,
        farfield_weight: float = 1e-3,
        freesurface_weight: float = 1e-3,
        farfield_margin_ratio: float = 0.08,
        interface_band: float = 0.08,
        inflow_speed: float = 0.3,
        rho_water: float = 1.0,
        rho_air: float = 1.225e-3,
        mu_water: float = 1e-2,
        mu_air: float = 1.8e-4,
        gravity: float = 1e-2,
        mu_t_max: float = 5.0,
    ):
        super().__init__()
        self.k = int(k)
        self.subsample = int(subsample)
        self.sigma = float(sigma)
        self.surface_eps = float(surface_eps)

        self.continuity_weight = float(continuity_weight)
        self.alpha_transport_weight = float(alpha_transport_weight)
        self.momentum_weight = float(momentum_weight)
        self.komega_weight = float(komega_weight)
        self.bc_weight = float(bc_weight)
        self.farfield_weight = float(farfield_weight)
        self.freesurface_weight = float(freesurface_weight)

        self.farfield_margin_ratio = float(farfield_margin_ratio)
        self.interface_band = float(interface_band)
        self.inflow_speed = float(inflow_speed)
        self.rho_water = float(rho_water)
        self.rho_air = float(rho_air)
        self.mu_water = float(mu_water)
        self.mu_air = float(mu_air)
        self.gravity = float(gravity)
        self.mu_t_max = float(mu_t_max)

        self.beta_star = 0.09
        self.beta_omega = 0.075
        self.alpha_omega = 5.0 / 9.0
        self.sigma_k = 0.5
        self.sigma_omega = 0.5

    def forward(
        self,
        x: torch.Tensor,
        full_state: torch.Tensor,
        prompt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zero = full_state.new_tensor(0.0)
        stats = {
            "dtc_full_continuity": zero,
            "dtc_full_alpha_transport": zero,
            "dtc_full_momentum": zero,
            "dtc_full_komega": zero,
            "dtc_full_bc": zero,
            "dtc_full_farfield": zero,
            "dtc_full_freesurface": zero,
            "dtc_full_total": zero,
        }

        if x.shape[-1] < 7 or full_state.shape[-1] < 7 or prompt.shape[-1] < 4:
            return zero, stats

        total = zero
        meters = {key: zero.clone() for key in stats.keys()}

        for batch_idx in range(x.shape[0]):
            sample_loss, sample_stats = self._sample_loss(
                sample_x=x[batch_idx],
                sample_state=full_state[batch_idx],
                sample_prompt=prompt[batch_idx],
            )
            total = total + sample_loss
            for key in meters:
                meters[key] = meters[key] + sample_stats[key]

        batch_size = float(max(1, x.shape[0]))
        stats = {key: value / batch_size for key, value in meters.items()}
        return total / batch_size, stats

    def _sample_loss(
        self,
        sample_x: torch.Tensor,
        sample_state: torch.Tensor,
        sample_prompt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        coords = sample_x[:, :3]
        sdf = sample_x[:, 3]
        normals = F.normalize(sample_x[:, 4:7], dim=-1, eps=1e-6)

        pressure = sample_state[:, 0]
        velocity = sample_state[:, 1:4]
        alpha = sample_state[:, 4]
        k_field = sample_state[:, 5]
        omega_field = sample_state[:, 6]

        surface_mask = sdf.abs() <= self.surface_eps
        volume_mask = ~surface_mask
        phase_anchor = (sample_prompt[:, 3] > 0.15).to(dtype=sample_state.dtype)

        if volume_mask.sum().item() <= max(8, self.k + 1):
            zero = sample_state.new_tensor(0.0)
            stats = {
                "dtc_full_continuity": zero,
                "dtc_full_alpha_transport": zero,
                "dtc_full_momentum": zero,
                "dtc_full_komega": zero,
                "dtc_full_bc": zero,
                "dtc_full_farfield": zero,
                "dtc_full_freesurface": zero,
                "dtc_full_total": zero,
            }
            return zero, stats

        vol_coords = coords[volume_mask]
        vol_velocity = velocity[volume_mask]
        vol_pressure = pressure[volume_mask]
        vol_alpha = alpha[volume_mask]
        vol_k = k_field[volume_mask]
        vol_omega = omega_field[volume_mask]
        vol_prompt = sample_prompt[volume_mask]
        vol_phase_anchor = phase_anchor[volume_mask]

        sub_idx = select_subsample_indices(vol_coords.shape[0], self.subsample, vol_coords.device)
        sub_coords = vol_coords[sub_idx]
        sub_velocity = vol_velocity[sub_idx]
        sub_pressure = vol_pressure[sub_idx]
        sub_alpha = vol_alpha[sub_idx]
        sub_k = vol_k[sub_idx]
        sub_omega = vol_omega[sub_idx]
        sub_prompt = vol_prompt[sub_idx]
        sub_phase_anchor = vol_phase_anchor[sub_idx]

        dist, _, laplacian = build_knn_graph(sub_coords, self.k, self.sigma)
        grad_ux = estimate_local_gradient(sub_coords, sub_velocity[:, 0], self.k, self.sigma, dist=dist)
        grad_uy = estimate_local_gradient(sub_coords, sub_velocity[:, 1], self.k, self.sigma, dist=dist)
        grad_uz = estimate_local_gradient(sub_coords, sub_velocity[:, 2], self.k, self.sigma, dist=dist)
        grad_p = estimate_local_gradient(sub_coords, sub_pressure, self.k, self.sigma, dist=dist)
        grad_alpha = estimate_local_gradient(sub_coords, sub_alpha, self.k, self.sigma, dist=dist)
        grad_k = estimate_local_gradient(sub_coords, sub_k, self.k, self.sigma, dist=dist)
        grad_omega = estimate_local_gradient(sub_coords, sub_omega, self.k, self.sigma, dist=dist)

        divergence = grad_ux[:, 0] + grad_uy[:, 1] + grad_uz[:, 2]
        continuity_loss = divergence.pow(2).mean()

        alpha_transport = (sub_velocity * grad_alpha).sum(dim=-1) + sub_alpha * divergence
        alpha_transport_loss = alpha_transport.pow(2).mean()

        rho = self._mixture(sub_alpha, self.rho_water, self.rho_air)
        mu = self._mixture(sub_alpha, self.mu_water, self.mu_air)
        mu_t = torch.clamp(rho * sub_k / sub_omega.clamp_min(1e-4), max=self.mu_t_max)
        mu_eff = mu + mu_t

        convection = torch.stack(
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
        gravity_vec = sub_coords.new_tensor([0.0, -self.gravity, 0.0])[None, :]
        momentum_residual = (
            rho[:, None] * convection
            + grad_p
            - mu_eff[:, None] * lap_u
            - rho[:, None] * gravity_vec
        )
        momentum_loss = self._normalized_residual_loss(momentum_residual)

        komega_loss = self._komega_loss(
            velocity=sub_velocity,
            grad_ux=grad_ux,
            grad_uy=grad_uy,
            grad_uz=grad_uz,
            grad_k=grad_k,
            grad_omega=grad_omega,
            laplacian=laplacian,
            rho=rho,
            mu_eff=mu_eff,
            k_field=sub_k,
            omega_field=sub_omega,
            mu_t=mu_t,
        )

        bc_loss = self._hull_bc_loss(surface_mask, velocity, normals)
        farfield_loss = self._farfield_loss(vol_coords, vol_velocity, vol_prompt, vol_phase_anchor, vol_alpha)
        freesurface_loss = self._free_surface_loss(vol_coords, vol_alpha, vol_phase_anchor)

        total = (
            self.continuity_weight * continuity_loss
            + self.alpha_transport_weight * alpha_transport_loss
            + self.momentum_weight * momentum_loss
            + self.komega_weight * komega_loss
            + self.bc_weight * bc_loss
            + self.farfield_weight * farfield_loss
            + self.freesurface_weight * freesurface_loss
        )

        stats = {
            "dtc_full_continuity": continuity_loss.detach(),
            "dtc_full_alpha_transport": alpha_transport_loss.detach(),
            "dtc_full_momentum": momentum_loss.detach(),
            "dtc_full_komega": komega_loss.detach(),
            "dtc_full_bc": bc_loss.detach(),
            "dtc_full_farfield": farfield_loss.detach(),
            "dtc_full_freesurface": freesurface_loss.detach(),
            "dtc_full_total": total.detach(),
        }
        return total, stats

    def _hull_bc_loss(
        self,
        surface_mask: torch.Tensor,
        velocity: torch.Tensor,
        normals: torch.Tensor,
    ) -> torch.Tensor:
        if surface_mask.sum().item() == 0:
            return velocity.new_tensor(0.0)
        surface_velocity = velocity[surface_mask]
        surface_normals = normals[surface_mask]
        normal_speed = (surface_velocity * surface_normals).sum(dim=-1, keepdim=True)
        tangential_velocity = surface_velocity - normal_speed * surface_normals
        return normal_speed.pow(2).mean() + tangential_velocity.pow(2).sum(dim=-1).mean()

    def _farfield_loss(
        self,
        coords: torch.Tensor,
        velocity: torch.Tensor,
        prompt: torch.Tensor,
        phase_anchor: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        farfield_mask = self._farfield_mask(coords)
        if farfield_mask.sum().item() == 0:
            return velocity.new_tensor(0.0)
        direction = F.normalize(prompt[:, :3], dim=-1, eps=1e-6)
        target_velocity = self.inflow_speed * direction
        vel_loss = (velocity[farfield_mask] - target_velocity[farfield_mask]).pow(2).mean()
        alpha_loss = (alpha[farfield_mask] - phase_anchor[farfield_mask]).pow(2).mean()
        return vel_loss + alpha_loss

    def _free_surface_loss(
        self,
        coords: torch.Tensor,
        alpha: torch.Tensor,
        phase_anchor: torch.Tensor,
    ) -> torch.Tensor:
        interface_mask = (coords[:, 1] - DTCHULL_WATERLINE_Y).abs() <= self.interface_band
        if interface_mask.sum().item() == 0:
            return F.binary_cross_entropy(alpha.clamp(1e-6, 1 - 1e-6), phase_anchor)
        alpha_loss = F.binary_cross_entropy(
            alpha[interface_mask].clamp(1e-6, 1 - 1e-6),
            phase_anchor[interface_mask],
        )
        bulk_anchor_loss = (alpha - phase_anchor).pow(2).mean()
        return 0.5 * (alpha_loss + bulk_anchor_loss)

    def _komega_loss(
        self,
        velocity: torch.Tensor,
        grad_ux: torch.Tensor,
        grad_uy: torch.Tensor,
        grad_uz: torch.Tensor,
        grad_k: torch.Tensor,
        grad_omega: torch.Tensor,
        laplacian: torch.Tensor,
        rho: torch.Tensor,
        mu_eff: torch.Tensor,
        k_field: torch.Tensor,
        omega_field: torch.Tensor,
        mu_t: torch.Tensor,
    ) -> torch.Tensor:
        s_xx = grad_ux[:, 0]
        s_yy = grad_uy[:, 1]
        s_zz = grad_uz[:, 2]
        s_xy = 0.5 * (grad_ux[:, 1] + grad_uy[:, 0])
        s_xz = 0.5 * (grad_ux[:, 2] + grad_uz[:, 0])
        s_yz = 0.5 * (grad_uy[:, 2] + grad_uz[:, 1])
        strain_sq = (
            2.0 * (s_xx.pow(2) + s_yy.pow(2) + s_zz.pow(2))
            + 4.0 * (s_xy.pow(2) + s_xz.pow(2) + s_yz.pow(2))
        )
        production = mu_t * strain_sq

        conv_k = (velocity * grad_k).sum(dim=-1)
        conv_omega = (velocity * grad_omega).sum(dim=-1)
        lap_k = laplacian @ k_field
        lap_omega = laplacian @ omega_field

        diff_k = (mu_eff / (rho.clamp_min(1e-6) * self.sigma_k)) * lap_k
        diff_omega = (mu_eff / (rho.clamp_min(1e-6) * self.sigma_omega)) * lap_omega

        k_residual = conv_k - diff_k - production / rho.clamp_min(1e-6) + self.beta_star * k_field * omega_field
        omega_source = self.alpha_omega * production * omega_field / (
            rho.clamp_min(1e-6) * k_field.clamp_min(1e-6)
        )
        omega_residual = conv_omega - diff_omega - omega_source + self.beta_omega * omega_field.pow(2)

        return 0.5 * (
            self._normalized_residual_loss(k_residual[:, None])
            + self._normalized_residual_loss(omega_residual[:, None])
        )

    def _farfield_mask(self, coords: torch.Tensor) -> torch.Tensor:
        coord_min = coords.min(dim=0).values
        coord_max = coords.max(dim=0).values
        extent = (coord_max - coord_min).clamp_min(1e-6)
        margin = self.farfield_margin_ratio * extent
        lower = coords <= (coord_min[None, :] + margin[None, :])
        upper = coords >= (coord_max[None, :] - margin[None, :])
        return (lower | upper).any(dim=-1)

    @staticmethod
    def _normalized_residual_loss(residual: torch.Tensor) -> torch.Tensor:
        scale = residual.abs().mean().detach().clamp_min(1e-6)
        return (residual / scale).pow(2).mean()

    @staticmethod
    def _mixture(alpha: torch.Tensor, water_value: float, air_value: float) -> torch.Tensor:
        return alpha * water_value + (1.0 - alpha) * air_value
