from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.full_physics_common import normalized_residual_loss, quantile_mask
from utils.graph_build import build_knn_graph, select_subsample_indices
from utils.local_grad import estimate_local_gradient


def build_crash_full_state(raw_state: torch.Tensor, num_steps: int) -> Dict[str, torch.Tensor]:
    state_dim = 13
    expected = int(num_steps) * state_dim
    if raw_state.shape[-1] < expected:
        raise ValueError(
            f"Crash full-physics mode expects raw_state with at least {expected} channels "
            f"for {num_steps} time steps of 13D state."
        )
    state = raw_state[:, :, :expected].reshape(raw_state.shape[0], raw_state.shape[1], int(num_steps), state_dim)
    disp = state[..., 0:3]
    vel = state[..., 3:6]
    acc = state[..., 6:9]
    sigma = F.softplus(state[..., 9:10])
    eps_p = F.softplus(state[..., 10:11])
    ep_bar_inc = F.softplus(state[..., 11:12])
    dmg_inc = F.softplus(state[..., 12:13])
    ep_bar = torch.cumsum(ep_bar_inc, dim=2)
    dmg = 1.0 - torch.exp(-torch.cumsum(dmg_inc, dim=2))
    return {
        "disp": disp,
        "vel": vel,
        "acc": acc,
        "sigma": sigma,
        "eps_p": eps_p,
        "ep_bar": ep_bar,
        "damage": dmg.clamp(0.0, 1.0),
    }


def project_crash_observation(full_state: Dict[str, torch.Tensor], beta: float = 20.0) -> torch.Tensor:
    sigma = full_state["sigma"].squeeze(-1)
    beta = max(float(beta), 1e-3)
    return (torch.logsumexp(beta * sigma, dim=2, keepdim=False) / beta).unsqueeze(-1)


class CrashFullPhysicsLoss(nn.Module):
    """
    Markdown-aligned crash full-physics loss with time-conditioned latent state:

      z(x, t) = {d, v, a, sigma_vm, eps_p, ep_bar, damage}
      y(x)    = softmax_t sigma_vm(x, t)

    This implementation emphasizes the core transient structure:
    - kinematic consistency across time
    - momentum surrogate on displacement/acceleration
    - constitutive consistency between strain and stress
    - monotone plastic / damage evolution
    - impact-direction initial/contact anchors from prompt
    """

    def __init__(
        self,
        num_steps: int = 8,
        k: int = 8,
        subsample: int = 4096,
        sigma: float = 0.0,
        kinematic_weight: float = 1e-3,
        momentum_weight: float = 1e-4,
        constitutive_weight: float = 1e-4,
        init_weight: float = 1e-3,
        contact_weight: float = 1e-3,
        rho: float = 1.0,
        youngs_modulus: float = 1.0,
        impact_speed: float = 0.5,
        max_soft_beta: float = 20.0,
        contact_front_quantile: float = 0.9,
    ):
        super().__init__()
        self.num_steps = int(num_steps)
        self.k = int(k)
        self.subsample = int(subsample)
        self.sigma = float(sigma)
        self.kinematic_weight = float(kinematic_weight)
        self.momentum_weight = float(momentum_weight)
        self.constitutive_weight = float(constitutive_weight)
        self.init_weight = float(init_weight)
        self.contact_weight = float(contact_weight)
        self.rho = float(rho)
        self.youngs_modulus = float(youngs_modulus)
        self.impact_speed = float(impact_speed)
        self.max_soft_beta = float(max_soft_beta)
        self.contact_front_quantile = float(contact_front_quantile)

    def forward(
        self,
        x: torch.Tensor,
        full_state: Dict[str, torch.Tensor],
        prompt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zero = x.new_tensor(0.0)
        meters = {
            "crash_full_kinematic": zero,
            "crash_full_momentum": zero,
            "crash_full_constitutive": zero,
            "crash_full_init": zero,
            "crash_full_contact": zero,
            "crash_full_total": zero,
        }
        total = zero
        batch_size = max(1, x.shape[0])
        for b in range(x.shape[0]):
            sample_state = {key: value[b] for key, value in full_state.items()}
            sample_loss, sample_stats = self._sample_loss(x[b], sample_state, prompt[b])
            total = total + sample_loss
            for key in meters:
                meters[key] = meters[key] + sample_stats[key]
        stats = {key: value / float(batch_size) for key, value in meters.items()}
        return total / float(batch_size), stats

    def _sample_loss(
        self,
        sample_x: torch.Tensor,
        sample_state: Dict[str, torch.Tensor],
        sample_prompt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        coords = sample_x[:, :3]
        disp = sample_state["disp"]
        vel = sample_state["vel"]
        acc = sample_state["acc"]
        sigma = sample_state["sigma"].squeeze(-1)
        eps_p = sample_state["eps_p"].squeeze(-1)
        ep_bar = sample_state["ep_bar"].squeeze(-1)
        damage = sample_state["damage"].squeeze(-1)

        dt = 1.0 / max(1, self.num_steps - 1)
        vel_fd = (disp[:, 1:, :] - disp[:, :-1, :]) / dt
        acc_fd = (vel[:, 1:, :] - vel[:, :-1, :]) / dt
        kinematic_loss = 0.5 * (
            (vel[:, :-1, :] - vel_fd).pow(2).mean()
            + (acc[:, :-1, :] - acc_fd).pow(2).mean()
        )

        sub_idx = select_subsample_indices(coords.shape[0], self.subsample, coords.device)
        sub_coords = coords[sub_idx]
        sub_disp = disp[sub_idx]
        sub_acc = acc[sub_idx]
        sub_sigma = sigma[sub_idx]
        sub_ep_bar = ep_bar[sub_idx]
        sub_damage = damage[sub_idx]

        dist, _, laplacian = build_knn_graph(sub_coords, self.k, self.sigma)
        momentum_terms = []
        constitutive_terms = []
        for t in range(self.num_steps):
            d_t = sub_disp[:, t, :]
            a_t = sub_acc[:, t, :]
            sigma_t = sub_sigma[:, t]
            ep_bar_t = sub_ep_bar[:, t]
            damage_t = sub_damage[:, t]

            lap_d = torch.stack(
                [
                    laplacian @ d_t[:, 0],
                    laplacian @ d_t[:, 1],
                    laplacian @ d_t[:, 2],
                ],
                dim=-1,
            )
            momentum_residual = self.rho * a_t - self.youngs_modulus * (1.0 - damage_t)[:, None] * lap_d
            momentum_terms.append(normalized_residual_loss(momentum_residual))

            grad_dx = estimate_local_gradient(sub_coords, d_t[:, 0], self.k, self.sigma, dist=dist)
            grad_dy = estimate_local_gradient(sub_coords, d_t[:, 1], self.k, self.sigma, dist=dist)
            grad_dz = estimate_local_gradient(sub_coords, d_t[:, 2], self.k, self.sigma, dist=dist)
            eq_strain = torch.sqrt(
                (
                    grad_dx.pow(2).sum(dim=-1)
                    + grad_dy.pow(2).sum(dim=-1)
                    + grad_dz.pow(2).sum(dim=-1)
                ).clamp_min(1e-12)
            )
            sigma_target = self.youngs_modulus * (1.0 - damage_t) * eq_strain / (1.0 + ep_bar_t)
            constitutive_terms.append(normalized_residual_loss((sigma_t - sigma_target)[:, None]))

        momentum_loss = torch.stack(momentum_terms).mean()
        constitutive_loss = torch.stack(constitutive_terms).mean()

        direction = F.normalize(sample_prompt[:, :3].mean(dim=0), dim=-1, eps=1e-6)
        speed_scale = sample_prompt[:, 3].mean().abs().clamp_min(1e-3)
        target_v0 = -(self.impact_speed * speed_scale) * direction[None, :]
        init_loss = (vel[:, 0, :] - target_v0).pow(2).mean()

        proj = coords @ direction
        front_mask = quantile_mask(proj, self.contact_front_quantile, largest=True)
        contact_loss = coords.new_tensor(0.0)
        if front_mask.any():
            front_coords = proj[front_mask]
            front_disp = (disp[front_mask] * direction[None, None, :]).sum(dim=-1)
            max_front = front_coords.max()
            gap = (max_front - front_coords)[:, None] - front_disp
            contact_loss = F.relu(-gap).pow(2).mean()

        total = (
            self.kinematic_weight * kinematic_loss
            + self.momentum_weight * momentum_loss
            + self.constitutive_weight * constitutive_loss
            + self.init_weight * init_loss
            + self.contact_weight * contact_loss
        )
        stats = {
            "crash_full_kinematic": kinematic_loss.detach(),
            "crash_full_momentum": momentum_loss.detach(),
            "crash_full_constitutive": constitutive_loss.detach(),
            "crash_full_init": init_loss.detach(),
            "crash_full_contact": contact_loss.detach(),
            "crash_full_total": total.detach(),
        }
        return total, stats
