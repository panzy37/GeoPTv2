import math

import torch
import torch.nn as nn


_ACTIVATIONS = {
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class TokenNonLocalBlock(nn.Module):
    """
    Non-local relation block with pooled context tokens.
    """

    def __init__(
        self,
        hidden_dim: int,
        reduction: int = 2,
        context_size: int = 128,
        dropout: float = 0.0,
        zero_init: bool = True,
    ):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")
        if context_size <= 0:
            raise ValueError("context_size must be positive.")

        self.hidden_dim = int(hidden_dim)
        self.inner_dim = max(1, self.hidden_dim // int(reduction))
        self.context_size = int(context_size)

        self.norm = nn.LayerNorm(self.hidden_dim)
        self.theta = nn.Linear(self.hidden_dim, self.inner_dim, bias=False)
        self.phi = nn.Linear(self.hidden_dim, self.inner_dim, bias=False)
        self.g = nn.Linear(self.hidden_dim, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, self.hidden_dim)
        self.dropout = nn.Dropout(dropout)

        if zero_init:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def _sample_context(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] <= self.context_size:
            return x
        idx = torch.linspace(0, x.shape[1] - 1, steps=self.context_size, device=x.device).round().long()
        return x.index_select(1, idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        context = self._sample_context(x)

        query = self.theta(x)
        key = self.phi(context)
        value = self.g(context)
        attn = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.inner_dim)
        attn = torch.softmax(attn, dim=-1)
        response = torch.matmul(attn, value)
        response = self.out_proj(self.dropout(response))
        return residual + response


class LocalDynamicsNonLocal(nn.Module):
    """
    Prompt-side local dynamics branch:
      global cond -> pointwise local cond -> local prompt

    The local condition correction is produced by a point MLP followed by a
    non-local token mixer. The final condition head is zero-initialized so the
    module starts from the original GeoPT prompt.
    """

    def __init__(
        self,
        point_dim: int,
        cond_dim: int,
        prompt_dim: int = 4,
        hidden_dim: int = 64,
        non_local_context: int = 128,
        non_local_reduction: int = 2,
        cond_scale: float = 1.0,
        act: str = "gelu",
    ):
        super().__init__()
        if act not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {act}")
        if cond_dim <= 0:
            raise ValueError("cond_dim must be positive for LocalDynamicsNonLocal.")

        activation = _ACTIVATIONS[act]
        self.cond_scale = float(cond_scale)
        self.cond_dim = int(cond_dim)

        self.local_encoder = nn.Sequential(
            nn.Linear(point_dim + cond_dim + prompt_dim, hidden_dim),
            activation(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            activation(),
        )
        self.non_local = TokenNonLocalBlock(
            hidden_dim=hidden_dim,
            reduction=non_local_reduction,
            context_size=non_local_context,
            dropout=0.0,
            zero_init=True,
        )
        self.cond_head = nn.Linear(hidden_dim, cond_dim)
        nn.init.zeros_(self.cond_head.weight)
        nn.init.zeros_(self.cond_head.bias)

    @staticmethod
    def _expand_cond(cond: torch.Tensor, num_points: int) -> torch.Tensor:
        if cond.ndim != 3:
            raise ValueError(f"cond must be [B, 1, C] or [B, N, C], got {tuple(cond.shape)}")
        if cond.shape[1] == 1:
            return cond.repeat(1, num_points, 1)
        if cond.shape[1] == num_points:
            return cond
        raise ValueError(
            f"LocalDynamicsNonLocal received cond with {cond.shape[1]} points but x has {num_points} points."
        )

    def forward(
        self,
        point_features: torch.Tensor,
        cond: torch.Tensor,
        base_prompt: torch.Tensor,
        prompt_builder,
        return_stats: bool = False,
    ):
        cond_field = self._expand_cond(cond, point_features.shape[1])
        hidden = self.local_encoder(torch.cat([point_features, cond_field, base_prompt], dim=-1))
        hidden = self.non_local(hidden)
        delta_cond = self.cond_head(hidden)
        local_cond = cond_field + self.cond_scale * delta_cond
        local_prompt = prompt_builder(point_features, local_cond)

        if return_stats:
            stats = {
                "local_dynamics_delta_cond_l2": delta_cond.pow(2).mean(),
                "local_dynamics_prompt_shift_l2": (local_prompt - base_prompt).pow(2).mean(),
            }
            return local_prompt, local_cond, stats
        return local_prompt, local_cond
