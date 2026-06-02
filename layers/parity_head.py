from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_signed_condition(cond: torch.Tensor, dynamics: str) -> torch.Tensor:
    if cond.ndim == 3:
        cond_case = cond[:, 0, :]
    elif cond.ndim == 2:
        cond_case = cond
    else:
        raise ValueError("Parity head expects cond shaped [B, C] or [B, 1, C].")

    if dynamics == "hull":
        return cond_case[:, :1]
    if dynamics == "craft":
        if cond_case.shape[-1] < 3:
            raise ValueError("Craft parity head expects cond[..., 2] to be sideslip beta.")
        return cond_case[:, 2:3]
    if dynamics == "crash":
        return cond_case[:, :1]
    raise ValueError(f"Parity head is not supported for dynamics={dynamics}.")


class ZeroInitParityHead(nn.Module):
    """
    y = y_base + y_even(|eta|) + sign(eta) * y_odd(|eta|)
    """

    def __init__(self, hidden_dim: int, out_dim: int, head_hidden_dim: int = 64, zero_init: bool = True):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.head_hidden_dim = int(head_hidden_dim)

        self.fc1 = nn.Linear(self.hidden_dim + 1, self.head_hidden_dim)
        self.fc_even = nn.Linear(self.head_hidden_dim, self.out_dim)
        self.fc_odd = nn.Linear(self.head_hidden_dim, self.out_dim)
        if zero_init:
            nn.init.zeros_(self.fc_even.weight)
            nn.init.zeros_(self.fc_even.bias)
            nn.init.zeros_(self.fc_odd.weight)
            nn.init.zeros_(self.fc_odd.bias)

    def forward(self, hidden: torch.Tensor, signed_scalar: torch.Tensor, return_delta: bool = False):
        if hidden.ndim != 3:
            raise ValueError("Parity head expects hidden shaped [B, N, C].")
        if signed_scalar.ndim == 2:
            signed_scalar = signed_scalar[:, None, :]
        if signed_scalar.ndim != 3 or signed_scalar.shape[-1] != 1:
            raise ValueError("Parity head expects signed_scalar shaped [B, 1, 1] or [B, N, 1].")
        if signed_scalar.shape[1] == 1:
            signed_scalar = signed_scalar.repeat(1, hidden.shape[1], 1)
        elif signed_scalar.shape[1] != hidden.shape[1]:
            raise ValueError("Parity head condition length must match the number of points.")

        eta_abs = signed_scalar.abs().to(dtype=hidden.dtype, device=hidden.device)
        eta_sign = torch.sign(signed_scalar).to(dtype=hidden.dtype, device=hidden.device)
        features = torch.cat([hidden, eta_abs], dim=-1)
        base = F.gelu(self.fc1(features))
        delta = self.fc_even(base) + eta_sign * self.fc_odd(base)
        if return_delta:
            return delta
        return delta
