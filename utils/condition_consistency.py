from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.prompt_fields import canonicalize_dynamics


class ConditionConsistencyRegularizer(nn.Module):
    """
    Local condition-consistency regularizer for downstream fine-tuning.

    The first version is intentionally conservative:
    - perturb the case condition by a small Gaussian delta
    - keep the geometry fixed
    - penalize large changes in the pooled penultimate hidden state and/or output
    """

    def __init__(
        self,
        dynamics: str,
        noise_scale: float = 0.02,
        target: str = "latent",
        detach_reference: bool = True,
    ):
        super().__init__()
        self.dynamics = canonicalize_dynamics(dynamics)
        self.noise_scale = float(noise_scale)
        self.target = target
        self.detach_reference = bool(detach_reference)
        if self.dynamics not in {"nasa", "hull", "craft", "crash"}:
            raise ValueError("Condition consistency currently supports NASA, DTCHull, AirCraft, and Car-Crash.")
        if self.target not in {"latent", "output", "both"}:
            raise ValueError(f"Unsupported condition_consistency_target: {self.target}")

    def perturb_condition(self, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        if self.noise_scale <= 0:
            delta = torch.zeros_like(cond)
            return cond, delta

        scale = torch.maximum(cond.abs(), torch.ones_like(cond))
        delta = torch.randn_like(cond) * (self.noise_scale * scale)
        perturbed = cond + delta
        return perturbed, delta

    def forward(
        self,
        reference_hidden: torch.Tensor,
        reference_out: torch.Tensor,
        perturbed_hidden: torch.Tensor,
        perturbed_out: torch.Tensor,
        delta_cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        ref_hidden = reference_hidden.detach() if self.detach_reference else reference_hidden
        ref_out = reference_out.detach() if self.detach_reference else reference_out

        stats: Dict[str, torch.Tensor] = {
            "condition_consistency_latent": reference_hidden.new_tensor(0.0),
            "condition_consistency_output": reference_hidden.new_tensor(0.0),
            "condition_perturb_norm": delta_cond.pow(2).mean().sqrt(),
        }

        loss_terms = []
        if self.target in {"latent", "both"}:
            ref_latent = ref_hidden.mean(dim=1)
            pert_latent = perturbed_hidden.mean(dim=1)
            latent_loss = F.mse_loss(pert_latent, ref_latent)
            stats["condition_consistency_latent"] = latent_loss
            loss_terms.append(latent_loss)

        if self.target in {"output", "both"}:
            output_loss = F.mse_loss(perturbed_out, ref_out)
            stats["condition_consistency_output"] = output_loss
            loss_terms.append(output_loss)

        if not loss_terms:
            total = reference_hidden.new_tensor(0.0)
        else:
            total = torch.stack(loss_terms).sum()
        stats["condition_consistency"] = total
        return total, stats
