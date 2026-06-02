from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    lines = [f"[ConditionAdapterNonFinite] stage={stage}"]
    for name, value in tensors.items():
        if torch.is_tensor(value):
            lines.append(_tensor_debug_summary(name, value))
        else:
            lines.append(f"{name}: type={type(value).__name__}")
    raise RuntimeError("\n".join(lines))


def ensure_module_finite(stage: str, module: nn.Module) -> None:
    bad = {}
    for name, param in module.named_parameters():
        if not torch.isfinite(param).all():
            bad[f"param::{name}"] = param
    for name, buffer in module.named_buffers():
        if torch.is_tensor(buffer) and not torch.isfinite(buffer).all():
            bad[f"buffer::{name}"] = buffer
    if bad:
        _raise_nonfinite(stage, **bad)


class SplineKANLayer(nn.Module):
    """
    Original-style KAN layer with per-edge B-spline expansions.

    Each output channel aggregates per-input univariate functions:

        y_j = sum_i [ w_base(i,j) * silu(x_i) + spline_{i,j}(x_i) ] + b_j

    where spline_{i,j} is represented on a fixed uniform B-spline grid.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        grid_size: int = 8,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        spline_order: int = 3,
        use_base: bool = True,
        zero_init: bool = False,
    ):
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("SplineKANLayer requires positive in_dim and out_dim.")
        if grid_size <= 1:
            raise ValueError("SplineKANLayer requires grid_size > 1.")
        if grid_max <= grid_min:
            raise ValueError("SplineKANLayer requires grid_max > grid_min.")
        if spline_order < 1:
            raise ValueError("SplineKANLayer requires spline_order >= 1.")

        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.grid_size = int(grid_size)
        self.grid_min = float(grid_min)
        self.grid_max = float(grid_max)
        self.spline_order = int(spline_order)
        self.use_base = bool(use_base)

        central_knots = torch.linspace(self.grid_min, self.grid_max, steps=self.grid_size + 1)
        step = (self.grid_max - self.grid_min) / float(self.grid_size)
        left_ext = central_knots[0] - step * torch.arange(self.spline_order, 0, -1, dtype=central_knots.dtype)
        right_ext = central_knots[-1] + step * torch.arange(1, self.spline_order + 1, dtype=central_knots.dtype)
        knots = torch.cat([left_ext, central_knots, right_ext], dim=0)
        num_basis = knots.numel() - self.spline_order - 1

        self.register_buffer("knots", knots)
        self.num_basis = int(num_basis)

        if self.use_base:
            self.base_weight = nn.Parameter(torch.empty(self.in_dim, self.out_dim))
        else:
            self.register_parameter("base_weight", None)
        self.spline_weight = nn.Parameter(torch.empty(self.in_dim, self.out_dim, self.num_basis))
        self.bias = nn.Parameter(torch.empty(self.out_dim))

        self.reset_parameters(zero_init=zero_init)

    def reset_parameters(self, zero_init: bool = False) -> None:
        if zero_init:
            if self.base_weight is not None:
                nn.init.zeros_(self.base_weight)
            nn.init.zeros_(self.spline_weight)
            nn.init.zeros_(self.bias)
            return
        if self.base_weight is not None:
            nn.init.xavier_uniform_(self.base_weight)
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.bias)

    def _bspline_basis(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate open uniform B-spline bases of degree `spline_order`.

        Input:
            x: [B, N, in_dim]
        Output:
            basis: [B, N, in_dim, num_basis]
        """
        knots = self.knots.to(device=x.device, dtype=x.dtype)
        x_expanded = x.unsqueeze(-1)

        basis = ((x_expanded >= knots[:-1]) & (x_expanded < knots[1:])).to(dtype=x.dtype)
        basis[..., -1:] = torch.where(
            x_expanded == knots[-1],
            torch.ones_like(basis[..., -1:]),
            basis[..., -1:],
        )

        for degree in range(1, self.spline_order + 1):
            left_den = (knots[degree:-1] - knots[: -(degree + 1)]).view(*([1] * (x.ndim - 1)), -1)
            right_den = (knots[degree + 1 :] - knots[1:-degree]).view(*([1] * (x.ndim - 1)), -1)

            left_coeff = torch.where(
                left_den.abs() > 0,
                (x_expanded - knots[: -(degree + 1)].view(*([1] * (x.ndim - 1)), -1)) / left_den,
                torch.zeros_like(left_den),
            )
            right_coeff = torch.where(
                right_den.abs() > 0,
                (knots[degree + 1 :].view(*([1] * (x.ndim - 1)), -1) - x_expanded) / right_den,
                torch.zeros_like(right_den),
            )

            basis = left_coeff * basis[..., :-1] + right_coeff * basis[..., 1:]
        return basis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"SplineKANLayer expects input shaped [B, N, C], got {tuple(x.shape)}.")
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"SplineKANLayer expected last dim {self.in_dim}, got {x.shape[-1]}.")

        basis = self._bspline_basis(x)
        out = torch.einsum("bnik,iok->bno", basis, self.spline_weight)
        if self.base_weight is not None:
            out = out + torch.einsum("bni,io->bno", F.silu(x), self.base_weight)
        out = out + self.bias.view(1, 1, -1)
        return out


class FastKANLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        grid_size: int = 8,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        use_base: bool = True,
        zero_init: bool = False,
    ):
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("FastKANLayer requires positive in_dim and out_dim.")
        if grid_size <= 1:
            raise ValueError("FastKANLayer requires grid_size > 1.")
        if grid_max <= grid_min:
            raise ValueError("FastKANLayer requires grid_max > grid_min.")

        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.grid_size = int(grid_size)
        self.grid_min = float(grid_min)
        self.grid_max = float(grid_max)
        self.use_base = bool(use_base)
        self.register_buffer(
            "grid",
            torch.linspace(self.grid_min, self.grid_max, steps=self.grid_size),
        )
        self.inv_bandwidth = float(self.grid_size - 1) / max(self.grid_max - self.grid_min, 1e-6)

        if self.use_base:
            self.base_weight = nn.Parameter(torch.empty(self.in_dim, self.out_dim))
        else:
            self.register_parameter("base_weight", None)
        self.spline_weight = nn.Parameter(torch.empty(self.in_dim, self.out_dim, self.grid_size))
        self.bias = nn.Parameter(torch.empty(self.out_dim))

        self.reset_parameters(zero_init=zero_init)

    def reset_parameters(self, zero_init: bool = False) -> None:
        if zero_init:
            if self.base_weight is not None:
                nn.init.zeros_(self.base_weight)
            nn.init.zeros_(self.spline_weight)
            nn.init.zeros_(self.bias)
            return
        if self.base_weight is not None:
            nn.init.xavier_uniform_(self.base_weight)
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"FastKANLayer expects input shaped [B, N, C], got {tuple(x.shape)}.")
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"FastKANLayer expected last dim {self.in_dim}, got {x.shape[-1]}.")

        x_expanded = x.unsqueeze(-1)
        basis = torch.exp(-((x_expanded - self.grid) * self.inv_bandwidth).pow(2))
        out = torch.einsum("bnig,iog->bno", basis, self.spline_weight)
        if self.base_weight is not None:
            out = out + torch.einsum("bni,io->bno", x, self.base_weight)
        out = out + self.bias.view(1, 1, -1)
        return out


class ZeroInitConditionAdapter(nn.Module):
    def __init__(
        self,
        cond_dim: int,
        hidden_dim: int,
        model_dim: int,
        mode: str = "residual",
        zero_init: bool = True,
        kan_grid_size: int = 8,
        kan_grid_min: float = -2.0,
        kan_grid_max: float = 2.0,
        kan_use_base: bool = True,
        kan_spline_order: int = 3,
    ):
        super().__init__()
        if mode not in {"residual", "kan", "spline_kan"}:
            raise ValueError(f"Unsupported condition adapter mode: {mode}")
        if cond_dim <= 0:
            raise ValueError("cond_dim must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if model_dim <= 0:
            raise ValueError("model_dim must be positive.")

        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.model_dim = model_dim
        self.mode = mode

        if self.mode == "residual":
            self.fc1 = nn.Linear(cond_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, model_dim)
        elif self.mode == "kan":
            self.cond_norm = nn.LayerNorm(cond_dim)
            self.kan1 = FastKANLayer(
                in_dim=cond_dim,
                out_dim=hidden_dim,
                grid_size=kan_grid_size,
                grid_min=kan_grid_min,
                grid_max=kan_grid_max,
                use_base=kan_use_base,
                zero_init=False,
            )
            self.kan2 = FastKANLayer(
                in_dim=hidden_dim,
                out_dim=model_dim,
                grid_size=kan_grid_size,
                grid_min=kan_grid_min,
                grid_max=kan_grid_max,
                use_base=kan_use_base,
                zero_init=zero_init,
            )
        else:
            self.cond_norm = nn.LayerNorm(cond_dim)
            self.kan1 = SplineKANLayer(
                in_dim=cond_dim,
                out_dim=hidden_dim,
                grid_size=kan_grid_size,
                grid_min=kan_grid_min,
                grid_max=kan_grid_max,
                spline_order=kan_spline_order,
                use_base=kan_use_base,
                zero_init=False,
            )
            self.kan2 = SplineKANLayer(
                in_dim=hidden_dim,
                out_dim=model_dim,
                grid_size=kan_grid_size,
                grid_min=kan_grid_min,
                grid_max=kan_grid_max,
                spline_order=kan_spline_order,
                use_base=kan_use_base,
                zero_init=zero_init,
            )
        self.reset_parameters(zero_init=zero_init)

    def reset_parameters(self, zero_init: bool = True) -> None:
        if self.mode == "residual":
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.zeros_(self.fc1.bias)
            if zero_init:
                nn.init.zeros_(self.fc2.weight)
                nn.init.zeros_(self.fc2.bias)
            else:
                nn.init.xavier_uniform_(self.fc2.weight)
                nn.init.zeros_(self.fc2.bias)
        elif self.mode == "kan":
            nn.init.ones_(self.cond_norm.weight)
            nn.init.zeros_(self.cond_norm.bias)
            self.kan1.reset_parameters(zero_init=False)
            self.kan2.reset_parameters(zero_init=zero_init)
        else:
            nn.init.ones_(self.cond_norm.weight)
            nn.init.zeros_(self.cond_norm.bias)
            self.kan1.reset_parameters(zero_init=False)
            self.kan2.reset_parameters(zero_init=zero_init)
        ensure_module_finite("condition_adapter.reset_parameters", self)

    def forward(self, h: torch.Tensor, cond_feats: torch.Tensor, return_delta: bool = False):
        if h.ndim != 3:
            raise ValueError(f"Adapter expects hidden states shaped [B, N, C], got {tuple(h.shape)}.")
        if cond_feats.ndim != 3:
            raise ValueError(f"Adapter expects cond_feats shaped [B, N, C_cond], got {tuple(cond_feats.shape)}.")
        if h.shape[:2] != cond_feats.shape[:2]:
            raise ValueError(
                "Adapter requires matching batch/point dimensions: "
                f"h={tuple(h.shape)} cond_feats={tuple(cond_feats.shape)}."
            )
        if cond_feats.shape[-1] != self.cond_dim:
            raise ValueError(
                f"Adapter cond_dim mismatch: expected {self.cond_dim}, got {cond_feats.shape[-1]}."
            )
        if h.shape[-1] != self.model_dim:
            raise ValueError(
                f"Adapter model_dim mismatch: expected {self.model_dim}, got {h.shape[-1]}."
            )

        cond_feats = cond_feats.to(device=h.device, dtype=h.dtype)
        ensure_module_finite("condition_adapter.pre_forward", self)
        if self.mode == "residual":
            hidden = self.fc1(cond_feats)
            if not torch.isfinite(hidden).all():
                _raise_nonfinite(
                    "condition_adapter.after_fc1",
                    cond_feats=cond_feats,
                    fc1_weight=self.fc1.weight,
                    fc1_bias=self.fc1.bias,
                    hidden=hidden,
                )
            hidden = F.gelu(hidden)
            delta = self.fc2(hidden)
            if not torch.isfinite(delta).all():
                _raise_nonfinite(
                    "condition_adapter.after_fc2",
                    hidden=hidden,
                    fc2_weight=self.fc2.weight,
                    fc2_bias=self.fc2.bias,
                    delta=delta,
                )
        elif self.mode == "kan":
            cond_feats = self.cond_norm(cond_feats)
            hidden = F.silu(self.kan1(cond_feats))
            delta = self.kan2(hidden)
        else:
            cond_feats = self.cond_norm(cond_feats)
            hidden = self.kan1(cond_feats)
            delta = self.kan2(hidden)
        if not torch.isfinite(delta).all():
            _raise_nonfinite("condition_adapter.delta", cond_feats=cond_feats, delta=delta)
        out = h + delta
        if not torch.isfinite(out).all():
            _raise_nonfinite("condition_adapter.out", h=h, delta=delta, out=out)
        if return_delta:
            return out, delta
        return out
