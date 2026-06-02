from __future__ import annotations

import argparse
import os
import random
from typing import Any, Dict, Tuple

import numpy as np
import torch

from utils.prompt_fields import canonicalize_dynamics


SUPPORTED_TTC_TASKS = {"nasa", "hull"}


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_supported_ttc_task(args) -> str:
    dynamics = canonicalize_dynamics(getattr(args, "dynamics", ""))
    if dynamics not in SUPPORTED_TTC_TASKS:
        raise ValueError(
            f"TTLC Phase 1 only supports NASA-CRM and DTCHull, got dynamics={getattr(args, 'dynamics', '')!r}."
        )
    return dynamics


def _runpy_bool_compat(value) -> bool:
    """
    Match the original run.py argparse behavior for `type=bool`.

    In the public GeoPT scripts, flags such as `--normalize 0` are parsed by
    argparse with `type=bool`, which evaluates the non-empty string `"0"` to
    True. TTLC needs to preserve that behavior for checkpoint/eval compatibility.
    """
    return bool(value)


def add_shared_geopt_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the subset of GeoPT runtime arguments required for TTLC scripts."""
    parser.add_argument("--gpu", type=str, default="0", help="GPU index to use")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--data_path", type=str, default="./data", help="data folder")
    parser.add_argument("--loader", type=str, default="NASA", help="dataset loader name")
    parser.add_argument("--ntrain", type=int, default=1000, help="number of training cases")
    parser.add_argument("--ntest", type=int, default=200, help="number of test cases")
    parser.add_argument("--batch-size", type=int, default=1, help="batch size")
    parser.add_argument(
        "--normalize",
        type=_runpy_bool_compat,
        default=False,
        help="whether outputs are normalized (kept compatible with run.py parsing)",
    )
    parser.add_argument(
        "--norm_type",
        type=str,
        default="UnitTransformer",
        help="dataset normalizer type",
    )
    parser.add_argument(
        "--geotype",
        type=str,
        default="unstructured",
        help="mesh type",
    )
    parser.add_argument("--space_dim", type=int, default=3, help="position dimension")
    parser.add_argument("--fun_dim", type=int, default=0, help="input observation dimension")
    parser.add_argument("--out_dim", type=int, default=1, help="output observation dimension")
    parser.add_argument("--task", type=str, default="GeoPT_finetune", help="GeoPT task name")
    parser.add_argument("--dynamics", type=str, default="nasa", help="downstream dynamics name")
    parser.add_argument("--craft_prompt_mode", type=str, default="legacy", help="craft prompt mode")
    parser.add_argument(
        "--craft_surface_incidence_scale",
        type=float,
        default=0.25,
        help="craft surface incidence scale",
    )
    parser.add_argument(
        "--aircraft_surface_scalar",
        type=str,
        default="none",
        help="AirCraft surface scalar override",
    )
    parser.add_argument(
        "--aircraft_streamwise_scale",
        type=float,
        default=1.0,
        help="AirCraft streamwise scale",
    )
    parser.add_argument(
        "--prompt_mode",
        type=str,
        default="manual",
        help="prompt builder mode",
    )
    parser.add_argument("--var_prompt_k", type=int, default=8, help="variational prompt graph k")
    parser.add_argument(
        "--var_prompt_subsample",
        type=int,
        default=512,
        help="variational prompt coarse subsample size",
    )
    parser.add_argument("--var_prompt_lambda", type=float, default=0.1, help="variational prompt lambda")
    parser.add_argument("--var_prompt_sigma", type=float, default=1.0, help="variational prompt sigma")
    parser.add_argument("--var_prompt_alpha", type=float, default=0.5, help="hybrid prompt blend")
    parser.add_argument("--var_prompt_cache", type=int, default=0, help="enable variational prompt cache")
    parser.add_argument(
        "--use_prompt_residual",
        type=int,
        default=0,
        help="enable zero-init residual prompt adapter",
    )
    parser.add_argument("--prompt_residual_hidden", type=int, default=64, help="prompt residual width")
    parser.add_argument("--prompt_residual_scale", type=float, default=1.0, help="prompt residual scale")
    parser.add_argument(
        "--use_condition_adapter",
        type=int,
        default=0,
        help="enable zero-init multi-channel condition adapter",
    )
    parser.add_argument("--adapter_hidden_dim", type=int, default=128, help="condition adapter width")
    parser.add_argument(
        "--adapter_layers",
        type=str,
        default="0,2,4,6",
        help="comma-separated adapter injection layers",
    )
    parser.add_argument("--adapter_mode", type=str, default="residual", help="condition adapter mode")
    parser.add_argument("--freeze_backbone_epochs", type=int, default=20, help="stage-1 freeze epochs")
    parser.add_argument("--partial_unfreeze_epochs", type=int, default=40, help="stage-2 epochs")
    parser.add_argument("--partial_unfreeze_last_k", type=int, default=4, help="stage-2 last K blocks")
    parser.add_argument("--lambda_adapter", type=float, default=0.0, help="adapter regularization weight")
    parser.add_argument("--model", type=str, default="Transolver", help="backbone name")
    parser.add_argument("--n_hidden", type=int, default=256, help="hidden dimension")
    parser.add_argument("--n_layers", type=int, default=8, help="number of backbone blocks")
    parser.add_argument("--n_heads", type=int, default=8, help="number of attention heads")
    parser.add_argument("--act", type=str, default="gelu", help="activation")
    parser.add_argument("--mlp_ratio", type=int, default=2, help="MLP ratio")
    parser.add_argument("--dropout", type=float, default=0.0, help="dropout")
    parser.add_argument("--checkpoint", type=int, default=0, help="gradient checkpoint flag")
    parser.add_argument("--slice_num", type=int, default=32, help="number of physical slices")
    parser.add_argument("--save_name", type=str, default="ttc_eval", help="placeholder experiment name")
    parser.add_argument("--vis_num", type=int, default=0, help="disable visualizations by default")
    parser.add_argument(
        "--ttlc_mode",
        type=str,
        default="hidden_anchor",
        help="TTLC latent mode. select from [case_mean, hidden_anchor]",
    )
    parser.add_argument(
        "--ttlc_anchor_count",
        type=int,
        default=64,
        help="number of anchor points used by hidden-anchor TTLC",
    )
    parser.add_argument(
        "--ttlc_interp_k",
        type=int,
        default=4,
        help="anchor count used to interpolate hidden-anchor corrections back to target points",
    )
    return parser


def unpack_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if isinstance(batch, dict):
        return batch["pos"], batch["fx"], batch["cond"], batch.get("y")
    if isinstance(batch, (tuple, list)):
        if len(batch) < 3:
            raise ValueError("Batch must contain at least (pos, fx, cond).")
        y = batch[3] if len(batch) > 3 else None
        return batch[0], batch[1], batch[2], y
    raise TypeError(f"Unsupported batch type: {type(batch)!r}")


def repack_batch(
    pos: torch.Tensor,
    fx: torch.Tensor,
    cond: torch.Tensor,
    y: torch.Tensor | None = None,
):
    if y is None:
        return (pos, fx, cond)
    return (pos, fx, cond, y)


def move_batch_to_device(batch: Any, device: torch.device | str):
    pos, fx, cond, y = unpack_batch(batch)
    pos = pos.to(device)
    fx = fx.to(device)
    cond = cond.to(device)
    if y is not None:
        y = y.to(device)
    return repack_batch(pos, fx, cond, y)


def freeze_experiment(exp) -> None:
    modules = [exp.model, getattr(exp, "prompt_adapter", None), getattr(exp, "condition_adapter", None)]
    for module in modules:
        if module is None:
            continue
        module.eval()
        for param in module.parameters():
            param.requires_grad = False


def load_experiment_checkpoint(exp, ckpt_path: str):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        exp.model.load_state_dict(state["model"])
        if getattr(exp, "prompt_adapter", None) is not None and "prompt_adapter" in state:
            exp.prompt_adapter.load_state_dict(state["prompt_adapter"])
        if getattr(exp, "condition_adapter", None) is not None and "condition_adapter" in state:
            exp.condition_adapter.load_adapter_state_dict(state["condition_adapter"])
    else:
        exp.model.load_state_dict(state)
    return exp


def load_basis(basis_path: str, device: torch.device | str | None = None) -> Dict[str, torch.Tensor]:
    if not os.path.exists(basis_path):
        raise FileNotFoundError(f"TTC basis file not found: {basis_path}")

    payload = torch.load(basis_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("TTC basis file must be a dictionary payload.")
    if "basis" not in payload or "mean" not in payload:
        raise ValueError("TTC basis payload must contain 'basis' and 'mean'.")

    basis = payload["basis"]
    mean = payload["mean"]
    if basis.ndim != 2:
        raise ValueError(f"Basis must have shape [D, r], got {tuple(basis.shape)}.")
    if mean.ndim != 1:
        raise ValueError(f"Basis mean must have shape [D], got {tuple(mean.shape)}.")
    if basis.shape[0] != mean.shape[0]:
        raise ValueError(
            f"Basis/mean dimension mismatch: basis={tuple(basis.shape)} mean={tuple(mean.shape)}."
        )

    if device is not None:
        payload["basis"] = basis.to(device)
        payload["mean"] = mean.to(device)
    return payload


def make_test_views(
    batch: Any,
    subsample_ratio: float = 0.5,
    max_points: int | None = None,
    generator: torch.Generator | None = None,
) -> Dict[str, Any]:
    """
    Build a lightweight pair of test-time views.

    Returns:
    - full_batch: original batch
    - sub_batch:  per-case point subsample
    - sub_idx:    the point indices used by the subsampled view
    """
    pos, fx, cond, y = unpack_batch(batch)
    num_points = pos.shape[1]
    target = max(1, int(num_points * subsample_ratio))
    if max_points is not None:
        target = min(target, int(max_points))
    target = min(target, num_points)

    if target >= num_points:
        sub_idx = torch.arange(num_points, device=pos.device)
    else:
        sub_idx = torch.randperm(num_points, device=pos.device, generator=generator)[:target]
        sub_idx = torch.sort(sub_idx).values

    sub_pos = pos.index_select(1, sub_idx)
    sub_fx = fx.index_select(1, sub_idx)
    sub_y = y.index_select(1, sub_idx) if y is not None and y.ndim >= 3 and y.shape[1] == num_points else y

    return {
        "full_batch": repack_batch(pos, fx, cond, y),
        "sub_batch": repack_batch(sub_pos, sub_fx, cond, sub_y),
        "sub_idx": sub_idx,
    }


def select_anchor_indices(num_points: int, anchor_count: int, device: torch.device) -> torch.Tensor:
    anchor_count = max(1, min(int(anchor_count), num_points))
    if anchor_count >= num_points:
        return torch.arange(num_points, device=device)
    return torch.linspace(0, num_points - 1, steps=anchor_count, device=device).long()


def interpolate_anchor_delta(
    anchor_coords: torch.Tensor,
    target_coords: torch.Tensor,
    delta_anchor: torch.Tensor,
    interp_k: int,
) -> torch.Tensor:
    """
    Interpolate per-anchor hidden corrections to arbitrary target coordinates.

    Shapes:
    - anchor_coords: [B, M, 3]
    - target_coords: [B, N, 3]
    - delta_anchor:  [B, M, C]
    Returns:
    - delta_field:   [B, N, C]
    """
    if anchor_coords.ndim != 3 or target_coords.ndim != 3 or delta_anchor.ndim != 3:
        raise ValueError("Anchor interpolation expects 3D tensors.")
    if anchor_coords.shape[:2] != delta_anchor.shape[:2]:
        raise ValueError(
            f"Anchor interpolation mismatch: anchor_coords={tuple(anchor_coords.shape)} delta_anchor={tuple(delta_anchor.shape)}."
        )

    dist = torch.cdist(target_coords, anchor_coords)
    k = max(1, min(int(interp_k), dist.shape[-1]))
    knn_dist, knn_idx = torch.topk(dist, k=k, dim=-1, largest=False)

    weights = 1.0 / knn_dist.clamp_min(1e-6)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    outputs = []
    for batch_idx in range(delta_anchor.shape[0]):
        gathered = delta_anchor[batch_idx][knn_idx[batch_idx]]
        outputs.append(torch.sum(gathered * weights[batch_idx].unsqueeze(-1), dim=1))
    return torch.stack(outputs, dim=0)


class GeoPTTTLCCodec(object):
    """
    Least-invasive latent codec for GeoPT TTLC.

    Supported modes:
    - case_mean:
        z0 = mean(H_penultimate, dim=points)
        decode by adding the same latent shift to every pointwise hidden state.
    - hidden_anchor:
        z0 = flatten(H_penultimate at anchor points)
        decode by interpolating corrected anchor-hidden deltas back to all points.
    """

    def __init__(self, exp):
        self.exp = exp
        self.dynamics = ensure_supported_ttc_task(exp.args)
        self.ttlc_mode = getattr(exp.args, "ttlc_mode", "hidden_anchor")
        if self.ttlc_mode not in {"case_mean", "hidden_anchor"}:
            raise ValueError(f"Unsupported ttlc_mode: {self.ttlc_mode}")
        self.anchor_count = int(getattr(exp.args, "ttlc_anchor_count", 64))
        self.interp_k = int(getattr(exp.args, "ttlc_interp_k", 4))
        if self.ttlc_mode == "hidden_anchor":
            self.latent_source = "penultimate_hidden_anchor"
        else:
            self.latent_source = "penultimate_mean_pool"

    def encode_case(self, batch: Any) -> torch.Tensor:
        context = self.prepare_context(batch)
        return context["latent"]

    def prepare_context(self, batch: Any) -> Dict[str, torch.Tensor]:
        pos, fx, cond, y = unpack_batch(batch)
        with torch.no_grad():
            prompt = self.exp._build_prompt(pos, cond)
            fx_prompt = torch.cat((fx, prompt), dim=-1)
            if self.exp.args.fun_dim == 0:
                fx_prompt = None

            if getattr(self.exp, "condition_adapter", None) is None:
                backbone = self.exp.model
                cond_feats = None
                adapters = None
            else:
                backbone = self.exp.condition_adapter.backbone
                cond_feats = self.exp._build_condition_features(pos, fx_prompt, cond, prompt, y=y)
                adapters = self.exp.condition_adapter.adapters

            penultimate = self._encode_penultimate(backbone, pos[:, :, :3], fx_prompt, adapters, cond_feats)
            if self.ttlc_mode == "hidden_anchor":
                anchor_idx = select_anchor_indices(penultimate.shape[1], self.anchor_count, penultimate.device)
                anchor_hidden = penultimate.index_select(1, anchor_idx)
                anchor_coords = pos[:, :, :3].index_select(1, anchor_idx)
                latent = anchor_hidden.reshape(anchor_hidden.shape[0], -1)
            else:
                anchor_idx = None
                anchor_hidden = None
                anchor_coords = None
                latent = penultimate.mean(dim=1)

        return {
            "pos": pos,
            "fx": fx,
            "cond": cond,
            "y": y,
            "prompt": prompt,
            "fx_prompt": fx_prompt,
            "cond_feats": cond_feats,
            "penultimate": penultimate,
            "latent": latent,
            "anchor_idx": anchor_idx,
            "anchor_hidden": anchor_hidden,
            "anchor_coords": anchor_coords,
            "backbone": backbone,
        }

    def decode_from_latent(
        self,
        latent: torch.Tensor,
        context: Dict[str, torch.Tensor],
        target_context: Dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if latent.ndim != 2:
            raise ValueError(f"Latent must have shape [B, D], got {tuple(latent.shape)}.")
        if latent.shape != context["latent"].shape:
            raise ValueError(
                f"Latent shape mismatch: expected {tuple(context['latent'].shape)}, got {tuple(latent.shape)}."
            )
        if target_context is None:
            target_context = context

        if self.ttlc_mode == "hidden_anchor":
            if context["anchor_hidden"] is None or context["anchor_coords"] is None:
                raise ValueError("Hidden-anchor TTLC requires anchor metadata in the reference context.")
            batch, anchor_count, hidden_dim = context["anchor_hidden"].shape
            corrected_anchor_hidden = latent.reshape(batch, anchor_count, hidden_dim)
            delta_anchor = corrected_anchor_hidden - context["anchor_hidden"]
            delta_field = interpolate_anchor_delta(
                anchor_coords=context["anchor_coords"],
                target_coords=target_context["pos"][:, :, :3],
                delta_anchor=delta_anchor,
                interp_k=self.interp_k,
            )
            hidden = target_context["penultimate"] + delta_field
        else:
            delta = latent - context["latent"]
            hidden = target_context["penultimate"] + delta[:, None, :]

        out = target_context["backbone"].blocks[-1](hidden)
        if self.exp.args.normalize:
            out = self.exp.dataset.y_normalizer.decode(out)
        return out

    def baseline_prediction(self, batch: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        context = self.prepare_context(batch)
        pred = self.decode_from_latent(context["latent"], context)
        return pred, context

    def _encode_penultimate(
        self,
        backbone,
        x: torch.Tensor,
        fx: torch.Tensor | None,
        adapters=None,
        cond_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self._embed_backbone(backbone, x, fx)
        for idx, block in enumerate(backbone.blocks[:-1]):
            hidden = block(hidden)
            if adapters is not None and str(idx) in adapters:
                hidden = adapters[str(idx)](hidden, cond_feats)
        return hidden

    def _embed_backbone(self, backbone, x: torch.Tensor, fx: torch.Tensor | None) -> torch.Tensor:
        if backbone.args.geotype == "unstructured":
            return self._embed_unstructured(backbone, x, fx)
        return self._embed_structured(backbone, x, fx)

    @staticmethod
    def _embed_unstructured(backbone, x: torch.Tensor, fx: torch.Tensor | None) -> torch.Tensor:
        if fx is not None:
            hidden = torch.cat((x, fx), dim=-1)
            hidden = backbone.preprocess(hidden)
        else:
            hidden = backbone.preprocess(x)
        return hidden + backbone.placeholder[None, None, :]

    @staticmethod
    def _embed_structured(backbone, x: torch.Tensor, fx: torch.Tensor | None) -> torch.Tensor:
        if backbone.args.unified_pos:
            x = backbone.pos.repeat(x.shape[0], 1, 1)
        if fx is not None:
            hidden = torch.cat((x, fx), dim=-1)
            hidden = backbone.preprocess(hidden)
        else:
            hidden = backbone.preprocess(x)
        return hidden + backbone.placeholder[None, None, :]
