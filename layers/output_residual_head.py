from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroInitOutputResidualHead(nn.Module):
    """
    Downstream residual head:
        y = y_base + Delta y

    The final projection is zero-initialized so the initial behavior is exactly
    equivalent to the original backbone output.
    """

    def __init__(
        self,
        hidden_dim: int,
        point_dim: int,
        prompt_dim: int,
        case_dim: int,
        out_dim: int,
        residual_hidden_dim: int,
        zero_init: bool = True,
    ):
        super().__init__()
        if hidden_dim <= 0 or point_dim <= 0 or prompt_dim <= 0 or case_dim <= 0 or out_dim <= 0:
            raise ValueError("All residual-head dimensions must be positive.")
        if residual_hidden_dim <= 0:
            raise ValueError("residual_hidden_dim must be positive.")

        self.hidden_dim = hidden_dim
        self.point_dim = point_dim
        self.prompt_dim = prompt_dim
        self.case_dim = case_dim
        self.out_dim = out_dim
        self.residual_hidden_dim = residual_hidden_dim
        self.input_dim = hidden_dim + point_dim + prompt_dim + case_dim

        self.fc1 = nn.Linear(self.input_dim, residual_hidden_dim)
        self.fc2 = nn.Linear(residual_hidden_dim, residual_hidden_dim)
        self.fc3 = nn.Linear(residual_hidden_dim, out_dim)
        if zero_init:
            nn.init.zeros_(self.fc3.weight)
            nn.init.zeros_(self.fc3.bias)

    def forward(
        self,
        hidden: torch.Tensor,
        point_feats: torch.Tensor,
        prompt: torch.Tensor,
        case_cond: torch.Tensor,
        return_delta: bool = False,
    ):
        if hidden.ndim != 3:
            raise ValueError(f"hidden must have shape [B, N, C], got {tuple(hidden.shape)}.")
        if point_feats.ndim != 3:
            raise ValueError(f"point_feats must have shape [B, N, C], got {tuple(point_feats.shape)}.")
        if prompt.ndim != 3:
            raise ValueError(f"prompt must have shape [B, N, 4], got {tuple(prompt.shape)}.")
        if case_cond.ndim != 3:
            raise ValueError(f"case_cond must have shape [B, N, C_case], got {tuple(case_cond.shape)}.")
        if hidden.shape[:2] != point_feats.shape[:2] or hidden.shape[:2] != prompt.shape[:2] or hidden.shape[:2] != case_cond.shape[:2]:
            raise ValueError(
                "Residual head requires matching batch/point dimensions: "
                f"hidden={tuple(hidden.shape)}, point_feats={tuple(point_feats.shape)}, "
                f"prompt={tuple(prompt.shape)}, case_cond={tuple(case_cond.shape)}."
            )
        if hidden.shape[-1] != self.hidden_dim:
            raise ValueError(f"Expected hidden dim {self.hidden_dim}, got {hidden.shape[-1]}.")
        if point_feats.shape[-1] != self.point_dim:
            raise ValueError(f"Expected point dim {self.point_dim}, got {point_feats.shape[-1]}.")
        if prompt.shape[-1] != self.prompt_dim:
            raise ValueError(f"Expected prompt dim {self.prompt_dim}, got {prompt.shape[-1]}.")
        if case_cond.shape[-1] != self.case_dim:
            raise ValueError(f"Expected case cond dim {self.case_dim}, got {case_cond.shape[-1]}.")

        point_feats = point_feats.to(device=hidden.device, dtype=hidden.dtype)
        prompt = prompt.to(device=hidden.device, dtype=hidden.dtype)
        case_cond = case_cond.to(device=hidden.device, dtype=hidden.dtype)
        features = torch.cat([hidden, point_feats, prompt, case_cond], dim=-1)
        delta = self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(features)))))
        if return_delta:
            return delta
        return delta
