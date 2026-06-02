from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrashTargetTransform:
    def __init__(self, mode: str = "none", eps: float = 1e-6):
        if mode not in {"none", "log1p", "sqrt"}:
            raise ValueError(f"Unsupported crash target transform mode: {mode}")
        self.mode = mode
        self.eps = float(eps)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return x
        x = torch.clamp(x, min=0.0)
        if self.mode == "log1p":
            return torch.log1p(x + self.eps)
        return torch.sqrt(x + self.eps)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return x
        if self.mode == "log1p":
            return torch.clamp(torch.expm1(x) - self.eps, min=0.0)
        return torch.clamp(x.pow(2) - self.eps, min=0.0)


class CrashAuxiliaryRegularizer(nn.Module):
    def __init__(
        self,
        hotspot_quantile: float = 0.95,
        hotspot_boost: float = 2.0,
        nonneg_floor: float = 0.0,
        hotspot_weight: float = 0.0,
        nonneg_weight: float = 0.0,
        use_huber: bool = True,
    ):
        super().__init__()
        self.hotspot_quantile = float(hotspot_quantile)
        self.hotspot_boost = float(hotspot_boost)
        self.nonneg_floor = float(nonneg_floor)
        self.hotspot_weight = float(hotspot_weight)
        self.nonneg_weight = float(nonneg_weight)
        self.use_huber = bool(use_huber)

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        pred = pred[..., :1]
        target = target[..., :1]
        hotspot_thr = torch.quantile(target.reshape(target.shape[0], -1), self.hotspot_quantile, dim=1)
        hotspot_thr = hotspot_thr[:, None, None]
        hotspot_mask = (target >= hotspot_thr).to(dtype=pred.dtype)
        hotspot_weights = 1.0 + self.hotspot_boost * hotspot_mask
        diff = pred - target
        if self.use_huber:
            hotspot_term = F.huber_loss(pred, target, reduction="none", delta=1.0)
        else:
            hotspot_term = diff.pow(2)
        hotspot_loss = (hotspot_weights * hotspot_term).mean()
        nonneg_loss = F.relu(self.nonneg_floor - pred).pow(2).mean()
        total = self.hotspot_weight * hotspot_loss + self.nonneg_weight * nonneg_loss
        stats = {
            "crash_hotspot_loss": hotspot_loss.detach(),
            "crash_nonneg_loss": nonneg_loss.detach(),
            "crash_aux_total": total.detach(),
            "crash_hotspot_ratio": hotspot_mask.mean().detach(),
        }
        return total, stats


class CrashAngleBucketHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        out_dim: int,
        bucket_deg: float = 10.0,
        bucket_embed_dim: int = 16,
        head_hidden_dim: int = 64,
        zero_init: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.bucket_deg = float(bucket_deg)
        self.bucket_embed_dim = int(bucket_embed_dim)
        self.head_hidden_dim = int(head_hidden_dim)

        self.bucket_embedding = nn.Embedding(3, self.bucket_embed_dim)
        self.fc1 = nn.Linear(self.hidden_dim + self.bucket_embed_dim, self.head_hidden_dim)
        self.fc2 = nn.Linear(self.head_hidden_dim, self.out_dim)
        if zero_init:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def _bucket_ids(self, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim == 3:
            angle = cond[:, 0, 0]
        elif cond.ndim == 2:
            angle = cond[:, 0]
        else:
            raise ValueError(f"CrashAngleBucketHead expects cond shaped [B, C] or [B, 1, C], got {tuple(cond.shape)}.")
        bucket = torch.full_like(angle, fill_value=1, dtype=torch.long)
        bucket = torch.where(angle < -self.bucket_deg, torch.zeros_like(bucket), bucket)
        bucket = torch.where(angle > self.bucket_deg, torch.full_like(bucket, 2), bucket)
        return bucket

    def forward(self, hidden: torch.Tensor, cond: torch.Tensor, return_delta: bool = False):
        if hidden.ndim != 3:
            raise ValueError(f"CrashAngleBucketHead expects hidden shaped [B, N, C], got {tuple(hidden.shape)}.")
        if hidden.shape[-1] != self.hidden_dim:
            raise ValueError(f"CrashAngleBucketHead expected hidden dim {self.hidden_dim}, got {hidden.shape[-1]}.")
        bucket_ids = self._bucket_ids(cond).to(device=hidden.device)
        bucket_embed = self.bucket_embedding(bucket_ids).unsqueeze(1).expand(-1, hidden.shape[1], -1)
        features = torch.cat([hidden, bucket_embed.to(dtype=hidden.dtype)], dim=-1)
        delta = self.fc2(F.gelu(self.fc1(features)))
        if return_delta:
            return delta
        return delta
