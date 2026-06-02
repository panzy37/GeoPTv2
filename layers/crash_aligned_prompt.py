from __future__ import annotations

import math

import torch
import torch.nn as nn


def _repeat_case_cond(cond: torch.Tensor) -> torch.Tensor:
    if cond.ndim == 3:
        if cond.shape[1] == 1:
            return cond[:, 0, :]
        return cond[:, 0, :]
    if cond.ndim == 2:
        return cond
    raise ValueError("CrashAlignedPrompt expects cond shaped [B, C] or [B, 1, C].")


def _rotate_xyz(features: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bnc,bcd->bnd", features, rotation)


class CrashAlignedPrompt(nn.Module):
    """
    Crash-specific prompt reparameterization:

        x_tilde = R(-theta) x
        n_tilde = R(-theta) n
        V_tilde = [1, 0, 0, g(x_tilde)]

    where

        g_i = a * (1 - xi_i)^alpha + b

    with learnable scalar parameters a, alpha, b initialized to the values
    described in the markdown proposal.
    """

    def __init__(
        self,
        init_a: float = 0.3,
        init_alpha: float = 1.0,
        init_b: float = 0.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = float(eps)
        self.a = nn.Parameter(torch.tensor(float(init_a), dtype=torch.float32))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(float(init_alpha)), dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor(float(init_b), dtype=torch.float32))

    def forward(
        self,
        pos: torch.Tensor,
        fx: torch.Tensor | None,
        cond: torch.Tensor,
        return_stats: bool = False,
    ):
        if pos.ndim != 3 or pos.shape[-1] < 3:
            raise ValueError("CrashAlignedPrompt expects pos shaped [B, N, C>=3].")

        cond_case = _repeat_case_cond(cond).to(device=pos.device, dtype=pos.dtype)
        angle_deg = cond_case[:, :1]
        angle_rad = torch.pi * angle_deg / 180.0
        cos_t = torch.cos(angle_rad)
        sin_t = torch.sin(angle_rad)
        zeros = torch.zeros_like(cos_t)
        ones = torch.ones_like(cos_t)

        # Row-vector convention: v_tilde = v @ R(-theta)
        rotation = torch.stack(
            [
                torch.cat([cos_t, zeros, -sin_t], dim=-1),
                torch.cat([zeros, ones, zeros], dim=-1),
                torch.cat([sin_t, zeros, cos_t], dim=-1),
            ],
            dim=1,
        )

        aligned_pos = pos.clone()
        aligned_pos[:, :, :3] = _rotate_xyz(pos[:, :, :3], rotation)
        if aligned_pos.shape[-1] >= 7:
            aligned_pos[:, :, 4:7] = _rotate_xyz(pos[:, :, 4:7], rotation)

        aligned_fx = None
        if fx is not None:
            aligned_fx = fx.clone()
            if aligned_fx.shape[-1] >= 3:
                aligned_fx[:, :, :3] = _rotate_xyz(fx[:, :, :3], rotation)
            if aligned_fx.shape[-1] >= 7:
                aligned_fx[:, :, 4:7] = _rotate_xyz(fx[:, :, 4:7], rotation)

        x_stream = aligned_pos[:, :, 0:1]
        x_min = x_stream.amin(dim=1, keepdim=True)
        x_max = x_stream.amax(dim=1, keepdim=True)
        xi = (x_stream - x_min) / (x_max - x_min + self.eps)

        alpha = torch.exp(self.log_alpha).to(dtype=pos.dtype, device=pos.device)
        a = self.a.to(dtype=pos.dtype, device=pos.device)
        b = self.b.to(dtype=pos.dtype, device=pos.device)
        g = a * torch.pow((1.0 - xi).clamp_min(0.0), alpha) + b

        direction = torch.zeros(pos.shape[0], pos.shape[1], 3, device=pos.device, dtype=pos.dtype)
        direction[:, :, 0] = 1.0
        prompt = torch.cat([direction, g], dim=-1)

        if not return_stats:
            return aligned_pos, aligned_fx, prompt, rotation

        stats = {
            "crash_align_a": a.detach(),
            "crash_align_alpha": alpha.detach(),
            "crash_align_b": b.detach(),
            "crash_align_g_mean": g.mean().detach(),
            "crash_align_g_std": g.std(unbiased=False).detach(),
        }
        return aligned_pos, aligned_fx, prompt, rotation, stats
