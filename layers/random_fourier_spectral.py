from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import math

import torch
import torch.nn as nn

from layers.Physics_Attention import Physics_Attention_Irregular_Mesh


def _as_layer_list(layers: Iterable[int] | str) -> List[int]:
    if isinstance(layers, str):
        layers = [part.strip() for part in layers.split(",") if part.strip()]
        return [int(part) for part in layers]
    return [int(layer) for layer in layers]


class SpectralAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, slice_num: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.attn = Physics_Attention_Irregular_Mesh(
            hidden_dim,
            heads=num_heads,
            dim_head=hidden_dim // num_heads,
            dropout=dropout,
            slice_num=slice_num,
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.attn(self.norm(hidden))


class RandomFourierSpectralBranch(nn.Module):
    def __init__(
        self,
        point_dim: int,
        cond_dim: int,
        hidden_dim: int,
        out_dim: int,
        inject_layers: Iterable[int] | str,
        rff_dim: int = 64,
        num_heads: int = 8,
        slice_num: int = 32,
        depth: int = 1,
        dropout: float = 0.0,
        scale: float = 1.0,
        seed: int = 42,
        output_mode: str = "hidden",
    ):
        super().__init__()
        self.point_dim = int(point_dim)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.inject_layers = _as_layer_list(inject_layers)
        self.rff_dim = int(rff_dim)
        self.scale = float(scale)
        self.seed = int(seed)
        self.output_mode = str(output_mode)

        # Use xyz + normals + raw point features + repeated case condition.
        self.input_dim = 3 + 3 + self.point_dim + self.cond_dim

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)
        basis = torch.randn(self.input_dim, self.rff_dim, generator=generator) * self.scale
        self.register_buffer("fourier_basis", basis, persistent=True)

        self.input_proj = nn.Linear(self.rff_dim * 2, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList(
            [SpectralAttentionBlock(hidden_dim, num_heads, slice_num, dropout) for _ in range(int(depth))]
        )
        if self.output_mode == "hidden":
            self.output_heads = nn.ModuleDict(
                {str(layer_idx): nn.Linear(hidden_dim, hidden_dim) for layer_idx in self.inject_layers}
            )
            self.output_residual = None
        elif self.output_mode == "output_residual":
            self.output_heads = nn.ModuleDict()
            self.output_residual = nn.Linear(hidden_dim, self.out_dim)
        else:
            raise ValueError("output_mode must be one of ['hidden', 'output_residual'].")
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.constant_(self.input_proj.bias, 0.0)
        nn.init.constant_(self.input_norm.weight, 1.0)
        nn.init.constant_(self.input_norm.bias, 0.0)
        for head in self.output_heads.values():
            nn.init.constant_(head.weight, 0.0)
            nn.init.constant_(head.bias, 0.0)
        if self.output_residual is not None:
            nn.init.constant_(self.output_residual.weight, 0.0)
            nn.init.constant_(self.output_residual.bias, 0.0)

    def _extract_normals(self, pos: torch.Tensor) -> torch.Tensor:
        if pos.shape[-1] >= 7:
            return pos[..., 4:7]
        return pos.new_zeros(pos.shape[0], pos.shape[1], 3)

    def _build_u(self, pos: torch.Tensor, fx: torch.Tensor | None, cond: torch.Tensor) -> torch.Tensor:
        xyz = pos[..., :3]
        normals = self._extract_normals(pos)
        point_feats = fx if fx is not None else pos
        if cond.dim() == 2:
            cond = cond.unsqueeze(1)
        cond_rep = cond.expand(-1, xyz.shape[1], -1)
        return torch.cat([xyz, normals, point_feats, cond_rep], dim=-1)

    def _random_fourier(self, u: torch.Tensor) -> torch.Tensor:
        projected = torch.matmul(u, self.fourier_basis)
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)

    def forward(
        self,
        pos: torch.Tensor,
        fx: torch.Tensor | None,
        cond: torch.Tensor,
    ) -> Tuple[Dict[int, torch.Tensor], torch.Tensor | None, Dict[str, torch.Tensor]]:
        u = self._build_u(pos, fx, cond)
        phi = self._random_fourier(u)
        hidden = self.input_proj(phi)
        hidden = self.input_norm(hidden)
        for block in self.blocks:
            hidden = block(hidden)

        deltas = {int(layer): head(hidden) for layer, head in self.output_heads.items()}
        output_delta = self.output_residual(hidden) if self.output_residual is not None else None
        reg = hidden.new_tensor(0.0)
        if deltas:
            reg = torch.stack([delta.pow(2).mean() for delta in deltas.values()]).mean()
        elif output_delta is not None:
            reg = output_delta.pow(2).mean()
        stats = {
            "spectral_reg": reg,
            "spectral_hidden_norm": hidden.pow(2).mean().sqrt().detach(),
        }
        return deltas, output_delta, stats
