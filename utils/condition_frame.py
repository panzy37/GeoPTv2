from __future__ import annotations

from typing import Dict, Optional

import torch


def _normalize(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return v / torch.norm(v, dim=-1, keepdim=True).clamp_min(eps)


def _repeat_cond(cond: torch.Tensor) -> torch.Tensor:
    if cond.ndim == 3:
        return cond[:, 0, :]
    if cond.ndim == 2:
        return cond
    raise ValueError("Condition frame expects cond shaped [B, C] or [B, 1, C].")


def condition_direction(cond: torch.Tensor, dynamics: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    cond_case = _repeat_cond(cond).to(device=device, dtype=dtype)
    if dynamics == "nasa":
        aoa = cond_case[:, 1:2]
        direction = torch.cat(
            [
                torch.cos(torch.pi * aoa / 180.0),
                torch.sin(torch.pi * aoa / 180.0),
                torch.zeros_like(aoa),
            ],
            dim=-1,
        )
    elif dynamics == "craft":
        aoa = cond_case[:, 1:2]
        beta = cond_case[:, 2:3]
        direction = torch.cat(
            [
                torch.cos(torch.pi * aoa / 180.0) * torch.cos(torch.pi * beta / 180.0),
                torch.sin(torch.pi * aoa / 180.0),
                torch.cos(torch.pi * aoa / 180.0) * torch.sin(torch.pi * beta / 180.0),
            ],
            dim=-1,
        )
    elif dynamics in {"hull", "crash"}:
        angle = cond_case[:, :1]
        direction = torch.cat(
            [
                torch.cos(torch.pi * angle / 180.0),
                torch.zeros_like(angle),
                torch.sin(torch.pi * angle / 180.0),
            ],
            dim=-1,
        )
    elif dynamics == "drivAerml":
        direction = torch.tensor([[1.0, 0.0, 0.0]], device=device, dtype=dtype).repeat(cond_case.shape[0], 1)
    else:
        raise ValueError(f"Condition-aligned frame is not supported for dynamics={dynamics}.")
    return _normalize(direction)


def build_condition_frame(cond: torch.Tensor, dynamics: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    e1 = condition_direction(cond, dynamics, dtype=dtype, device=device)
    up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype)[None, :].repeat(e1.shape[0], 1)
    alt = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)[None, :].repeat(e1.shape[0], 1)
    proj = (up * e1).sum(dim=-1, keepdim=True)
    e2 = up - proj * e1
    fallback_mask = torch.norm(e2, dim=-1, keepdim=True) < 1e-4
    alt_proj = (alt * e1).sum(dim=-1, keepdim=True)
    alt_e2 = alt - alt_proj * e1
    e2 = torch.where(fallback_mask, alt_e2, e2)
    e2 = _normalize(e2)
    e3 = _normalize(torch.cross(e1, e2, dim=-1))
    return torch.stack([e1, e2, e3], dim=-1)


def rotate_vectors(v: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bnc,bcd->bnd", v, rotation)


def inverse_rotate_vectors(v: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bnc,bdc->bnd", v, rotation)


def transform_position_features(pos: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    transformed = pos.clone()
    transformed[:, :, :3] = rotate_vectors(pos[:, :, :3], rotation)
    if transformed.shape[-1] >= 7:
        transformed[:, :, 4:7] = rotate_vectors(pos[:, :, 4:7], rotation)
    return transformed


def rotate_prompt(prompt: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    rotated = prompt.clone()
    rotated[:, :, :3] = rotate_vectors(prompt[:, :, :3], rotation)
    return rotated


def inverse_rotate_output(out: torch.Tensor, rotation: Optional[torch.Tensor], dynamics: str) -> torch.Tensor:
    if rotation is None:
        return out
    rotated = out.clone()
    if dynamics in {"hull", "drivAerml"} and out.shape[-1] >= 4:
        rotated[:, :, 1:4] = inverse_rotate_vectors(out[:, :, 1:4], rotation)
    return rotated


def build_background_field(
    pos: torch.Tensor,
    prompt: torch.Tensor,
    dynamics: str,
    out_dim: int,
    speed_scale: float = 0.3,
) -> torch.Tensor:
    background = pos.new_zeros(pos.shape[0], pos.shape[1], out_dim)
    if dynamics in {"hull", "drivAerml"} and out_dim >= 4:
        direction = _normalize(prompt[:, :, :3])
        background[:, :, 1:4] = direction * float(speed_scale)
    return background
