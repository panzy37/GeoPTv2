from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint

from layers.condition_adapter import ZeroInitConditionAdapter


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
    lines = [f"[AdapterWrapperNonFinite] stage={stage}"]
    for name, value in tensors.items():
        if torch.is_tensor(value):
            lines.append(_tensor_debug_summary(name, value))
        else:
            lines.append(f"{name}: type={type(value).__name__}")
    raise RuntimeError("\n".join(lines))


def _module_nonfinite_tensors(prefix: str, module: nn.Module) -> Dict[str, torch.Tensor]:
    bad = {}
    for name, param in module.named_parameters():
        if not torch.isfinite(param).all():
            bad[f"{prefix}.param::{name}"] = param
    for name, buffer in module.named_buffers():
        if torch.is_tensor(buffer) and not torch.isfinite(buffer).all():
            bad[f"{prefix}.buffer::{name}"] = buffer
    return bad


class GeoPTWithConditionAdapter(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        inject_layers: Iterable[int],
        cond_dim: Optional[int],
        hidden_dim: int,
        adapter_mode: str = "residual",
        adapter_kwargs: Optional[Mapping[str, object]] = None,
        layer_cond_dims: Optional[Mapping[int, int]] = None,
        layer_roles: Optional[Mapping[int, str]] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.adapter_mode = adapter_mode
        self.adapter_kwargs = dict(adapter_kwargs or {})
        self.inject_layers, self.ignored_layers = self._sanitize_inject_layers(inject_layers)
        valid_layer_set = set(self.inject_layers)
        self.layer_roles = {int(layer_idx): role for layer_idx, role in (layer_roles or {}).items()}
        self.layer_cond_dims = {
            int(layer_idx): int(layer_dim) for layer_idx, layer_dim in (layer_cond_dims or {}).items()
        }
        self.layer_roles = {
            layer_idx: role for layer_idx, role in self.layer_roles.items() if layer_idx in valid_layer_set
        }
        self.layer_cond_dims = {
            layer_idx: layer_dim for layer_idx, layer_dim in self.layer_cond_dims.items() if layer_idx in valid_layer_set
        }
        self.adapters = nn.ModuleDict(
            {
                str(layer_idx): ZeroInitConditionAdapter(
                    cond_dim=self._resolve_adapter_cond_dim(layer_idx),
                    hidden_dim=hidden_dim,
                    model_dim=self.backbone.args.n_hidden,
                    mode=adapter_mode,
                    **self.adapter_kwargs,
                )
                for layer_idx in self.inject_layers
            }
        )

    def forward(self, x: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        return self.backbone(x, fx)

    def forward_with_cond(
        self,
        x: torch.Tensor,
        fx: torch.Tensor,
        cond_feats: torch.Tensor,
        retrieval_context=None,
        return_adapter_stats: bool = False,
    ):
        if return_adapter_stats:
            out, _, stats = self.forward_with_cond_features(
                x,
                fx,
                cond_feats,
                retrieval_context=retrieval_context,
                return_adapter_stats=True,
            )
            return out, stats
        out, _ = self.forward_with_cond_features(
            x,
            fx,
            cond_feats,
            retrieval_context=retrieval_context,
            return_adapter_stats=False,
        )
        return out

    def forward_with_cond_features(
        self,
        x: torch.Tensor,
        fx: torch.Tensor,
        cond_feats,
        retrieval_context=None,
        spectral_deltas: Optional[Mapping[int, torch.Tensor]] = None,
        return_adapter_stats: bool = False,
    ):
        hidden = self._embed(x, fx)
        if not torch.isfinite(hidden).all():
            _raise_nonfinite("adapter_wrapper.embed", x=x, fx=fx, hidden=hidden)
        reg_terms = []

        for idx, block in enumerate(self.backbone.blocks[:-1]):
            if self.backbone.args.checkpoint:
                hidden = checkpoint.checkpoint(block, hidden)
            else:
                hidden = block(hidden)
            if not torch.isfinite(hidden).all():
                bad = _module_nonfinite_tensors(f"backbone.blocks[{idx}]", block)
                _raise_nonfinite(f"adapter_wrapper.block_{idx}", hidden=hidden, **bad)

            if idx == 0 and retrieval_context is not None and getattr(self.backbone, "use_retrieval_adapter", False):
                hidden = self.backbone.fuse_retrieval_context(hidden, retrieval_context)
                if not torch.isfinite(hidden).all():
                    bad = _module_nonfinite_tensors("backbone.retrieval_adapter", self.backbone.retrieval_adapter)
                    _raise_nonfinite("adapter_wrapper.retrieval_adapter", hidden=hidden, **bad)

            if str(idx) in self.adapters:
                layer_cond_feats = self._resolve_layer_cond_feats(idx, cond_feats)
                hidden, delta = self.adapters[str(idx)](hidden, layer_cond_feats, return_delta=True)
                if not torch.isfinite(delta).all() or not torch.isfinite(hidden).all():
                    bad = _module_nonfinite_tensors(f"adapter[{idx}]", self.adapters[str(idx)])
                    _raise_nonfinite(
                        f"adapter_wrapper.adapter_{idx}",
                        layer_cond_feats=layer_cond_feats,
                        delta=delta,
                        hidden=hidden,
                        **bad,
                    )
                reg_terms.append(delta.pow(2).mean())
            if spectral_deltas is not None and idx in spectral_deltas:
                hidden = hidden + spectral_deltas[idx]
                if not torch.isfinite(hidden).all():
                    _raise_nonfinite(
                        f"adapter_wrapper.spectral_{idx}",
                        spectral_delta=spectral_deltas[idx],
                        hidden=hidden,
                    )

        penultimate = hidden
        if not torch.isfinite(penultimate).all():
            _raise_nonfinite("adapter_wrapper.penultimate", penultimate=penultimate)
        final_block = self.backbone.blocks[-1]
        if self.backbone.args.checkpoint:
            out = checkpoint.checkpoint(final_block, penultimate)
        else:
            out = final_block(penultimate)
        if not torch.isfinite(out).all():
            bad = _module_nonfinite_tensors("backbone.final_block", final_block)
            _raise_nonfinite("adapter_wrapper.final_block", penultimate=penultimate, out=out, **bad)

        stats = {"adapter_reg": penultimate.new_tensor(0.0)}
        if reg_terms:
            stats["adapter_reg"] = torch.stack(reg_terms).mean()
        if return_adapter_stats:
            return out, penultimate, stats
        return out, penultimate

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        return self.adapters.state_dict()

    def load_adapter_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.adapters.load_state_dict(state_dict)

    def freeze_backbone(self, train_head: bool = True) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        if train_head:
            self._set_output_head_grad(True)

    def unfreeze_last_k_blocks(self, k: int, train_head: bool = True) -> None:
        self.freeze_backbone(train_head=train_head)
        if k <= 0:
            return
        start_idx = max(0, len(self.backbone.blocks) - int(k))
        for block in self.backbone.blocks[start_idx:]:
            for param in block.parameters():
                param.requires_grad = True
        if train_head:
            self._set_output_head_grad(True)

    def unfreeze_all_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True

    def trainable_block_indices(self) -> List[int]:
        active = []
        for idx, block in enumerate(self.backbone.blocks):
            if any(param.requires_grad for param in block.parameters()):
                active.append(idx)
        return active

    def _embed(self, x: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        if self.backbone.args.geotype == "unstructured":
            return self._embed_unstructured(x, fx)
        return self._embed_structured(x, fx)

    def _embed_unstructured(self, x: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        if fx is not None:
            hidden = torch.cat((x, fx), dim=-1)
            hidden = self.backbone.preprocess(hidden)
        else:
            hidden = self.backbone.preprocess(x)
        return hidden + self.backbone.placeholder[None, None, :]

    def _embed_structured(self, x: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        if self.backbone.args.unified_pos:
            x = self.backbone.pos.repeat(x.shape[0], 1, 1)
        if fx is not None:
            hidden = torch.cat((x, fx), dim=-1)
            hidden = self.backbone.preprocess(hidden)
        else:
            hidden = self.backbone.preprocess(x)
        return hidden + self.backbone.placeholder[None, None, :]

    def _sanitize_inject_layers(self, inject_layers: Iterable[int]) -> Tuple[List[int], List[int]]:
        if isinstance(inject_layers, str):
            raw_layers = [layer.strip() for layer in inject_layers.split(",") if layer.strip()]
            inject_layers = [int(layer) for layer in raw_layers]
        valid = []
        ignored = []
        last_hidden_idx = max(-1, len(self.backbone.blocks) - 2)
        for layer_idx in inject_layers:
            if layer_idx < 0 or layer_idx > last_hidden_idx:
                ignored.append(layer_idx)
                continue
            if layer_idx not in valid:
                valid.append(layer_idx)
        return valid, ignored

    def _resolve_adapter_cond_dim(self, layer_idx: int) -> int:
        if layer_idx in self.layer_cond_dims:
            return self.layer_cond_dims[layer_idx]
        if self.cond_dim is None:
            raise ValueError(
                "GeoPTWithConditionAdapter requires cond_dim or layer_cond_dims "
                f"for injected layer {layer_idx}."
            )
        return self.cond_dim

    def _resolve_layer_cond_feats(self, layer_idx: int, cond_feats):
        if isinstance(cond_feats, torch.Tensor):
            return cond_feats
        if not isinstance(cond_feats, dict):
            raise TypeError(
                "Condition adapter expects cond_feats to be either a tensor "
                "or a dict keyed by hierarchical adapter role."
            )
        role = self.layer_roles.get(layer_idx)
        if role is None:
            raise KeyError(f"No hierarchical adapter role configured for layer {layer_idx}.")
        if role not in cond_feats:
            raise KeyError(
                f"Missing condition features for role '{role}' at layer {layer_idx}. "
                f"Available roles: {sorted(cond_feats.keys())}"
            )
        return cond_feats[role]

    def _set_output_head_grad(self, enabled: bool) -> None:
        last_block = self.backbone.blocks[-1]
        for name in ["ln_3", "mlp2", "out"]:
            module = getattr(last_block, name, None)
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad = enabled
