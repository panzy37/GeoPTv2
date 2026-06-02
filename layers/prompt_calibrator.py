from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroInitPromptCalibrator(nn.Module):
    """
    Lightweight prompt calibrator:
        V_tilde = Psi(c, x, V_base)

    The last layer is zero-initialized so the initial behavior is exactly the
    same as the original hand-crafted prompt.
    """

    def __init__(
        self,
        point_dim: int,
        cond_dim: int,
        hidden_dim: int = 64,
        max_log_scale: float = 0.4,
        zero_init: bool = True,
    ):
        super().__init__()
        self.point_dim = int(point_dim)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_log_scale = float(max_log_scale)
        input_dim = self.point_dim + 4 + self.cond_dim

        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_out = nn.Linear(self.hidden_dim, 5)
        if zero_init:
            nn.init.zeros_(self.fc_out.weight)
            nn.init.zeros_(self.fc_out.bias)

    def forward(self, point_feats: torch.Tensor, cond: torch.Tensor, base_prompt: torch.Tensor, return_stats: bool = False):
        if point_feats.ndim != 3 or base_prompt.ndim != 3:
            raise ValueError("Prompt calibrator expects point_feats and base_prompt with shape [B, N, C].")
        if cond.ndim != 3:
            raise ValueError("Prompt calibrator expects cond with shape [B, 1, C] or [B, N, C].")
        if cond.shape[1] == 1:
            cond = cond.repeat(1, point_feats.shape[1], 1)
        elif cond.shape[1] != point_feats.shape[1]:
            raise ValueError("Prompt calibrator cond point count must match the point cloud.")

        features = torch.cat([point_feats, base_prompt, cond.to(dtype=point_feats.dtype, device=point_feats.device)], dim=-1)
        raw = self.fc_out(F.gelu(self.fc2(F.gelu(self.fc1(features)))))

        delta_dir = raw[..., :3]
        log_scale = self.max_log_scale * torch.tanh(raw[..., 3:4])
        extra_delta = raw[..., 4:5]

        base_dir = base_prompt[..., :3]
        base_mag = torch.norm(base_dir, dim=-1, keepdim=True).clamp_min(1e-6)
        direction = F.normalize(base_dir + delta_dir, dim=-1) * base_mag * torch.exp(log_scale)
        extra = base_prompt[..., 3:4] + extra_delta
        calibrated = torch.cat([direction, extra], dim=-1)

        if not return_stats:
            return calibrated
        stats = {
            "prompt_calibrator_dir_shift_l2": (direction - base_prompt[..., :3]).pow(2).mean().detach(),
            "prompt_calibrator_extra_shift_l2": (extra - base_prompt[..., 3:4]).pow(2).mean().detach(),
            "prompt_calibrator_log_scale_abs": log_scale.abs().mean().detach(),
        }
        return calibrated, stats
