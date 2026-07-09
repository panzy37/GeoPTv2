from __future__ import annotations

import math
from typing import Dict, Optional, Type

import torch
import torch.nn as nn


def _tensor_debug_summary(name: str, value: torch.Tensor) -> str:
    shape = tuple(value.shape)
    dtype = str(value.dtype)
    device = str(value.device)
    total = int(value.numel())
    finite_mask = torch.isfinite(value)
    finite = int(finite_mask.sum().item())
    nan_count = int(torch.isnan(value).sum().item()) if value.is_floating_point() else 0
    inf_count = int(torch.isinf(value).sum().item()) if value.is_floating_point() else 0
    if finite > 0:
        finite_vals = value[finite_mask]
        min_val = float(finite_vals.min().item())
        max_val = float(finite_vals.max().item())
        mean_val = float(finite_vals.mean().item())
    else:
        min_val = float("nan")
        max_val = float("nan")
        mean_val = float("nan")
    return (
        f"{name}: shape={shape} dtype={dtype} device={device} "
        f"finite={finite}/{total} nan={nan_count} inf={inf_count} "
        f"min={min_val:.6e} max={max_val:.6e} mean={mean_val:.6e}"
    )


def _raise_nonfinite(stage: str, **tensors) -> None:
    lines = [f"[LearnablePromptNonFinite] stage={stage}"]
    for name, value in tensors.items():
        if torch.is_tensor(value):
            lines.append(_tensor_debug_summary(name, value))
        else:
            lines.append(f"{name}: type={type(value).__name__}")
    raise RuntimeError("\n".join(lines))


def _assert_module_finite(stage: str, module: nn.Module) -> None:
    bad = {}
    for name, param in module.named_parameters():
        if not torch.isfinite(param).all():
            bad[f"param::{name}"] = param
    for name, buffer in module.named_buffers():
        if torch.is_tensor(buffer) and not torch.isfinite(buffer).all():
            bad[f"buffer::{name}"] = buffer
    if bad:
        _raise_nonfinite(stage, **bad)


def ensure_module_finite(stage: str, module: nn.Module) -> None:
    _assert_module_finite(stage, module)


class AdvancedSEBlock(nn.Module):
    def __init__(self, channel: int, cond_dim: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channel // reduction)
        se_in_dim = channel * 2 + cond_dim
        self.fc = nn.Sequential(
            nn.Linear(se_in_dim, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, channel, bias=False),
            nn.Sigmoid(),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.fc:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x_mean = x.mean(dim=1, keepdim=True)
        x_max = x.max(dim=1, keepdim=True)[0]
        if cond.dim() == 2:
            cond = cond.unsqueeze(1)
        global_desc = torch.cat([x_mean, x_max, cond], dim=-1)
        y = self.fc(global_desc)
        return x * y


class GenericLocalDynamicsMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.act1 = nn.GELU()

        self.se = AdvancedSEBlock(channel=hidden_dim, cond_dim=cond_dim, reduction=4)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.act2 = nn.GELU()

        self.out = nn.Linear(hidden_dim, cond_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.ones_(self.norm1.weight)
        nn.init.zeros_(self.norm1.bias)

        self.se.reset_parameters()

        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.ones_(self.norm2.weight)
        nn.init.zeros_(self.norm2.bias)

        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        _assert_module_finite("generic_mlp.reset_parameters", self)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        if cond.dim() == 2:
            cond = cond.unsqueeze(1)
        cond_expanded = cond.expand(-1, n, -1)
        features = torch.cat([x, cond_expanded], dim=-1)
        if not torch.isfinite(features).all():
            _raise_nonfinite("generic_mlp.features", x=x, cond=cond, features=features)

        if not torch.isfinite(self.fc1.weight).all() or not torch.isfinite(self.fc1.bias).all():
            _raise_nonfinite(
                "generic_mlp.fc1_params",
                features=features,
                fc1_weight=self.fc1.weight,
                fc1_bias=self.fc1.bias,
                norm1_weight=self.norm1.weight,
                norm1_bias=self.norm1.bias,
            )
        linear1 = self.fc1(features)
        if not torch.isfinite(linear1).all():
            _raise_nonfinite(
                "generic_mlp.after_fc1_linear",
                features=features,
                linear1=linear1,
                fc1_weight=self.fc1.weight,
                fc1_bias=self.fc1.bias,
            )
        normed1 = self.norm1(linear1)
        if not torch.isfinite(normed1).all():
            _raise_nonfinite(
                "generic_mlp.after_fc1_norm",
                linear1=linear1,
                normed1=normed1,
                norm1_weight=self.norm1.weight,
                norm1_bias=self.norm1.bias,
            )
        h = self.act1(normed1)
        if not torch.isfinite(h).all():
            _raise_nonfinite("generic_mlp.after_fc1_act", normed1=normed1, h=h)
        h = self.se(h, cond)
        if not torch.isfinite(h).all():
            _raise_nonfinite("generic_mlp.after_se", cond=cond, h=h)
        linear2 = self.fc2(h)
        if not torch.isfinite(linear2).all():
            _raise_nonfinite(
                "generic_mlp.after_fc2_linear",
                h=h,
                linear2=linear2,
                fc2_weight=self.fc2.weight,
                fc2_bias=self.fc2.bias,
            )
        normed2 = self.norm2(linear2)
        if not torch.isfinite(normed2).all():
            _raise_nonfinite(
                "generic_mlp.after_fc2_norm",
                linear2=linear2,
                normed2=normed2,
                norm2_weight=self.norm2.weight,
                norm2_bias=self.norm2.bias,
            )
        h = self.act2(normed2)
        if not torch.isfinite(h).all():
            _raise_nonfinite("generic_mlp.after_fc2_act", normed2=normed2, h=h)
        out = self.out(h)
        if not torch.isfinite(out).all():
            _raise_nonfinite("generic_mlp.out", h=h, out=out)
        return out


class ZeroInitLearnablePromptFusion(nn.Module):
    """
    Couple the collaborator's learnable prompt with the original manual prompt
    through a zero-init residual gate:

        prompt = manual + gate(x, c, manual, learnable) * (learnable - manual)

    The last layer is zero-initialized so the fused prompt starts exactly from
    the manual GeoPT prompt and gradually learns how much of the learnable
    prompt should be injected.
    """

    def __init__(self, point_dim: int, cond_dim: int, hidden_dim: int = 32, prompt_dim: int = 4):
        super().__init__()
        in_dim = int(point_dim) + int(cond_dim) + int(prompt_dim) * 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, prompt_dim),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        first = self.net[0]
        last = self.net[-1]
        nn.init.xavier_uniform_(first.weight)
        nn.init.zeros_(first.bias)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        _assert_module_finite("learnable_prompt_fusion.reset_parameters", self)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        manual_prompt: torch.Tensor,
        learnable_prompt: torch.Tensor,
        return_stats: bool = False,
    ):
        if cond.dim() == 2:
            cond = cond.unsqueeze(1)
        if cond.shape[1] == 1:
            cond = cond.expand(-1, x.shape[1], -1)
        elif cond.shape[1] != x.shape[1]:
            raise ValueError(
                "Prompt fusion expects cond shaped [B, 1, C] or [B, N, C], "
                f"got {tuple(cond.shape)} for x with {x.shape[1]} points."
            )

        safe_x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        safe_cond = torch.nan_to_num(cond, nan=0.0, posinf=0.0, neginf=0.0)
        safe_manual = torch.nan_to_num(manual_prompt, nan=0.0, posinf=0.0, neginf=0.0)
        safe_learnable = torch.nan_to_num(learnable_prompt, nan=0.0, posinf=0.0, neginf=0.0)
        fusion_in = torch.cat([safe_x, safe_cond, safe_manual, safe_learnable], dim=-1)
        first = self.net[0]
        last = self.net[-1]
        if not torch.isfinite(first.weight).all() or not torch.isfinite(first.bias).all():
            _raise_nonfinite(
                "prompt_fusion.first_params",
                fusion_in=fusion_in,
                first_weight=first.weight,
                first_bias=first.bias,
            )
        hidden = first(fusion_in)
        if not torch.isfinite(hidden).all():
            _raise_nonfinite(
                "prompt_fusion.after_first_linear",
                fusion_in=fusion_in,
                hidden=hidden,
                first_weight=first.weight,
                first_bias=first.bias,
            )
        hidden = self.net[1](hidden)
        if not torch.isfinite(hidden).all():
            _raise_nonfinite("prompt_fusion.after_first_act", hidden=hidden)
        if not torch.isfinite(last.weight).all() or not torch.isfinite(last.bias).all():
            _raise_nonfinite(
                "prompt_fusion.last_params",
                hidden=hidden,
                last_weight=last.weight,
                last_bias=last.bias,
            )
        gate_logits = last(hidden)
        if not torch.isfinite(gate_logits).all():
            _raise_nonfinite(
                "prompt_fusion.after_last_linear",
                hidden=hidden,
                gate_logits=gate_logits,
                last_weight=last.weight,
                last_bias=last.bias,
            )
        gate = torch.tanh(gate_logits)
        if not torch.isfinite(gate).all():
            _raise_nonfinite("prompt_fusion.after_tanh", gate_logits=gate_logits, gate=gate)
        delta = learnable_prompt - manual_prompt
        safe_delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        fused = safe_manual + gate * safe_delta
        if not torch.isfinite(fused).all():
            _raise_nonfinite(
                "prompt_fusion.fused",
                gate=gate,
                safe_delta=safe_delta,
                safe_manual=safe_manual,
                fused=fused,
            )

        if not return_stats:
            return fused
        stats = {
            "learnable_prompt_gate_abs": gate.abs().mean(),
            "learnable_prompt_delta_abs": torch.nan_to_num(delta.abs(), nan=0.0, posinf=0.0, neginf=0.0).mean(),
            "learnable_prompt_residual_abs": torch.nan_to_num((gate * safe_delta).abs(), nan=0.0, posinf=0.0, neginf=0.0).mean(),
            "learnable_prompt_nonfinite_ratio": (~torch.isfinite(learnable_prompt)).to(dtype=gate.dtype).mean(),
            "manual_prompt_nonfinite_ratio": (~torch.isfinite(manual_prompt)).to(dtype=gate.dtype).mean(),
        }
        return fused, stats


class _BaseLearnableDynamics(nn.Module):
    def __init__(self, point_dim: int, cond_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.point_dim = int(point_dim)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.mlp = GenericLocalDynamicsMLP(
            in_dim=self.point_dim + self.cond_dim,
            hidden_dim=self.hidden_dim,
            cond_dim=self.cond_dim,
        )

    def reset_parameters(self) -> None:
        self.mlp.reset_parameters()

    @staticmethod
    def _expand_cond(cond: torch.Tensor, num_points: int) -> torch.Tensor:
        if cond.dim() == 2:
            cond = cond.unsqueeze(1)
        if cond.shape[1] == 1:
            return cond.expand(-1, num_points, -1)
        if cond.shape[1] == num_points:
            return cond
        raise ValueError("Learnable dynamics prompt expects cond shaped [B, 1, C] or [B, N, C].")


class CraftLearnableDynamics(_BaseLearnableDynamics):
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        cond_exp = self._expand_cond(cond, n)
        dtype = x.dtype

        deltas = self.mlp(x, cond)
        local_mach = cond_exp[:, :, 0:1] + deltas[:, :, 0:1]
        local_aoa = cond_exp[:, :, 1:2] + deltas[:, :, 1:2]
        local_beta = cond_exp[:, :, 2:3] + deltas[:, :, 2:3]

        vx = torch.cos(math.pi * local_aoa / 180.0) * torch.cos(math.pi * local_beta / 180.0)
        vy = torch.sin(math.pi * local_aoa / 180.0)
        vz = torch.cos(math.pi * local_aoa / 180.0) * torch.sin(math.pi * local_beta / 180.0)
        extra = local_mach / 3.0
        return torch.cat([vx, vy, vz, extra], dim=-1).to(dtype)


class NasaLearnableDynamics(_BaseLearnableDynamics):
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        cond_exp = self._expand_cond(cond, n)
        dtype = x.dtype

        deltas = self.mlp(x, cond)
        local_mach = cond_exp[:, :, 0:1] + deltas[:, :, 0:1]
        local_aoa = cond_exp[:, :, 1:2] + deltas[:, :, 1:2]

        vx = torch.cos(math.pi * local_aoa / 180.0)
        vy = torch.sin(math.pi * local_aoa / 180.0)
        vz = torch.zeros_like(vx)
        extra = local_mach * 1.6
        return torch.cat([vx, vy, vz, extra], dim=-1).to(dtype)


class CrashLearnableDynamics(_BaseLearnableDynamics):
    def __init__(self, point_dim: int, cond_dim: int, hidden_dim: int = 64):
        super().__init__(point_dim=point_dim, cond_dim=cond_dim, hidden_dim=hidden_dim)
        self.learnable_base_speed_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.max_angle_delta_deg = 15.0

    def reset_parameters(self) -> None:
        super().reset_parameters()
        with torch.no_grad():
            self.learnable_base_speed_logit.fill_(0.0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        cond_exp = self._expand_cond(cond, n)
        dtype = x.dtype

        deltas = self.mlp(x, cond)
        angle_delta = self.max_angle_delta_deg * torch.tanh(deltas[..., :1])
        local_angle = cond_exp[..., :1] + angle_delta
        if not torch.isfinite(local_angle).all():
            _raise_nonfinite(
                "crash.local_angle",
                x=x,
                cond=cond,
                cond_exp=cond_exp,
                deltas=deltas,
                angle_delta=angle_delta,
                local_angle=local_angle,
            )

        vx = torch.cos(math.pi * local_angle / 180.0)
        vy = torch.zeros_like(vx)
        vz = torch.sin(math.pi * local_angle / 180.0)

        x_max = torch.max(x[:, :, 0:1], dim=1, keepdim=True)[0]
        x_min = torch.min(x[:, :, 0:1], dim=1, keepdim=True)[0]
        speed = (x[:, :, 0:1] - x_min) / (x_max - x_min + 1e-8)
        base_speed = torch.sigmoid(self.learnable_base_speed_logit).to(device=x.device, dtype=dtype)
        extra = speed * base_speed
        prompt = torch.cat([vx, vy, vz, extra], dim=-1).to(dtype)
        if not torch.isfinite(prompt).all():
            _raise_nonfinite(
                "crash.prompt",
                x=x,
                cond=cond,
                deltas=deltas,
                local_angle=local_angle,
                vx=vx,
                vy=vy,
                vz=vz,
                speed=speed,
                base_speed=base_speed,
                extra=extra,
                prompt=prompt,
            )
        return prompt


class HullLearnableDynamics(_BaseLearnableDynamics):
    def __init__(self, point_dim: int, cond_dim: int, hidden_dim: int = 64):
        super().__init__(point_dim=point_dim, cond_dim=cond_dim, hidden_dim=hidden_dim)
        self.learnable_base_speed = nn.Parameter(torch.tensor(0.3, dtype=torch.float32))

    def reset_parameters(self) -> None:
        super().reset_parameters()
        with torch.no_grad():
            self.learnable_base_speed.fill_(0.3)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        cond_exp = self._expand_cond(cond, n)
        dtype = x.dtype

        deltas = self.mlp(x, cond)
        local_angle = cond_exp[..., :1] + deltas[..., :1]

        vx = torch.cos(math.pi * local_angle / 180.0)
        vy = torch.zeros_like(vx)
        vz = torch.sin(math.pi * local_angle / 180.0)
        thr = 0.17428
        mask = (x[:, :, 1] > thr).unsqueeze(-1)
        extra = self.learnable_base_speed.to(device=x.device, dtype=dtype) * (~mask).to(dtype)
        return torch.cat([vx, vy, vz, extra], dim=-1).to(dtype)


class DrivAerMLLearnableDynamics(_BaseLearnableDynamics):
    """
    Port of the collaborator's idea, adapted to the public repo.

    The public DrivAerML loader currently only exposes a 1D constant cond field,
    so we default the global yaw angle to zero when cond has only one channel.
    """

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        cond_exp = self._expand_cond(cond, n)
        dtype = x.dtype

        deltas = self.mlp(x, cond)
        local_speed = 0.3 + deltas[..., 0:1]
        if cond_exp.shape[-1] >= 2:
            base_angle = cond_exp[..., 1:2]
        else:
            base_angle = torch.zeros_like(local_speed)
        if deltas.shape[-1] >= 2:
            angle_delta = deltas[..., 1:2]
        else:
            angle_delta = torch.zeros_like(local_speed)
        local_angle = base_angle + angle_delta

        vx = torch.cos(math.pi * local_angle / 180.0)
        vy = torch.sin(math.pi * local_angle / 180.0)
        vz = torch.zeros_like(vx)
        return torch.cat([vx, vy, vz, local_speed], dim=-1).to(dtype)


_REGISTRY: Dict[str, Type[_BaseLearnableDynamics]] = {
    "craft": CraftLearnableDynamics,
    "nasa": NasaLearnableDynamics,
    "crash": CrashLearnableDynamics,
    "hull": HullLearnableDynamics,
    "drivAerml": DrivAerMLLearnableDynamics,
}

_ALIASES: Dict[str, str] = {
    "Craft": "craft",
    "NASA": "nasa",
    "Hull": "hull",
    "Car": "drivAerml",
    "drivAerML": "drivAerml",
}


def canonicalize_learnable_dynamics(dynamics: str) -> str:
    return _ALIASES.get(dynamics, dynamics)


def build_learnable_dynamics_prompt(
    dynamics: str,
    point_dim: int,
    cond_dim: int,
    hidden_dim: int = 64,
) -> nn.Module:
    dynamics = canonicalize_learnable_dynamics(dynamics)
    if dynamics not in _REGISTRY:
        raise ValueError(f"Unknown learnable dynamics='{dynamics}'. Supported: {list(_REGISTRY.keys())}")
    module = _REGISTRY[dynamics](point_dim=point_dim, cond_dim=cond_dim, hidden_dim=hidden_dim)
    _assert_module_finite("build_learnable_dynamics_prompt", module)
    return module


def compute_direction_aux_loss(
    dynamics: str,
    predicted_prompt: torch.Tensor,
    target: torch.Tensor,
) -> Optional[torch.Tensor]:
    dynamics = canonicalize_learnable_dynamics(dynamics)
    if dynamics not in {"craft", "hull", "drivAerml"}:
        return None
    if predicted_prompt.shape[-1] < 3:
        return None

    pred_dir = predicted_prompt[:, :, :3]
    if dynamics == "craft":
        v_true = target[:, :, 2:5]
    elif dynamics == "drivAerml":
        v_true = target[:, :, 1:4]
    else:
        v_raw = target[:, :, 1:4]
        v_true = torch.zeros_like(v_raw)
        v_true[:, :, 0] = -v_raw[:, :, 0]
        v_true[:, :, 1] = v_raw[:, :, 2]
        v_true[:, :, 2] = v_raw[:, :, 1]

    v_true_unit = torch.nn.functional.normalize(v_true, p=2, dim=-1, eps=1e-8)
    pred_unit = torch.nn.functional.normalize(pred_dir, p=2, dim=-1, eps=1e-8)
    cos_sim = torch.sum(pred_unit * v_true_unit, dim=-1)
    return torch.mean(1.0 - cos_sim)


def default_direction_aux_weight(dynamics: str) -> float:
    dynamics = canonicalize_learnable_dynamics(dynamics)
    if dynamics == "hull":
        return 1.5
    if dynamics in {"craft", "drivAerml"}:
        return 1.0
    return 0.0
