from __future__ import annotations

from typing import Any, Dict, List

import torch

from ttc.objectives import consistency_loss, proximity_loss, smoothness_loss
from ttc.utils import GeoPTTTLCCodec, freeze_experiment, load_basis, make_test_views


class TestTimeLowRankCorrection(object):
    """
    Inference-time low-rank latent refinement for GeoPT.

    The backbone remains frozen. Only the low-rank coefficients `alpha` are optimized:
        z = z0 + B @ alpha
    where:
        z0 is the case latent from the frozen model,
        B is a PCA/SVD basis extracted offline from training latents.
    """

    def __init__(
        self,
        exp,
        basis_path: str,
        steps: int = 15,
        lr: float = 0.05,
        lambda_cons: float = 1.0,
        lambda_smooth: float = 0.1,
        lambda_prox: float = 1e-3,
        view_subsample_ratio: float = 0.5,
        view_subsample_points: int | None = None,
        smooth_k: int = 8,
        smooth_subsample: int = 1024,
    ):
        self.exp = exp
        self.codec = GeoPTTTLCCodec(exp)
        self.basis_payload = load_basis(basis_path)
        self.steps = int(steps)
        self.lr = float(lr)
        self.lambda_cons = float(lambda_cons)
        self.lambda_smooth = float(lambda_smooth)
        self.lambda_prox = float(lambda_prox)
        self.view_subsample_ratio = float(view_subsample_ratio)
        self.view_subsample_points = view_subsample_points
        self.smooth_k = int(smooth_k)
        self.smooth_subsample = int(smooth_subsample)
        freeze_experiment(exp)

    def refine(self, batch: Any) -> Dict[str, Any]:
        views = make_test_views(
            batch,
            subsample_ratio=self.view_subsample_ratio,
            max_points=self.view_subsample_points,
        )
        full_context = self.codec.prepare_context(views["full_batch"])
        sub_context = self.codec.prepare_context(views["sub_batch"])

        basis = self._prepare_basis(full_context["latent"])
        pred_before = self.codec.decode_from_latent(full_context["latent"], full_context)
        alpha = torch.nn.Parameter(
            torch.zeros(full_context["latent"].shape[0], basis.shape[1], device=basis.device, dtype=basis.dtype)
        )

        if self.steps <= 0:
            return {
                "pred_before": pred_before,
                "pred_after": pred_before.clone(),
                "alpha": alpha.detach(),
                "loss_trace": [],
            }

        optimizer = torch.optim.Adam([alpha], lr=self.lr)
        loss_trace: List[Dict[str, float]] = []
        pred_after = pred_before

        for step in range(self.steps):
            optimizer.zero_grad()
            delta = alpha @ basis.transpose(0, 1)
            corrected_latent = full_context["latent"] + delta
            pred_full = self.codec.decode_from_latent(corrected_latent, full_context)
            pred_sub = self.codec.decode_from_latent(corrected_latent, full_context, target_context=sub_context)

            loss_cons = consistency_loss(pred_full, pred_sub, views["sub_idx"])
            loss_smooth = smoothness_loss(
                full_context["pos"][:, :, :3],
                pred_full,
                k=self.smooth_k,
                subsample=self.smooth_subsample,
            )
            loss_prox = proximity_loss(alpha)
            loss = (
                self.lambda_cons * loss_cons
                + self.lambda_smooth * loss_smooth
                + self.lambda_prox * loss_prox
            )

            if not torch.isfinite(loss):
                raise ValueError(f"TTLC encountered a non-finite loss at step {step}: {loss.item()}")

            loss.backward()
            optimizer.step()
            pred_after = pred_full.detach()
            loss_trace.append(
                {
                    "step": float(step),
                    "loss": float(loss.item()),
                    "consistency": float(loss_cons.item()),
                    "smoothness": float(loss_smooth.item()),
                    "proximity": float(loss_prox.item()),
                }
            )

        final_delta = alpha @ basis.transpose(0, 1)
        pred_after = self.codec.decode_from_latent(full_context["latent"] + final_delta, full_context).detach()
        if not torch.isfinite(pred_after).all():
            raise ValueError("TTLC produced NaN/Inf predictions after refinement.")

        return {
            "pred_before": pred_before,
            "pred_after": pred_after,
            "alpha": alpha.detach(),
            "loss_trace": loss_trace,
        }

    def _prepare_basis(self, latent: torch.Tensor) -> torch.Tensor:
        basis = self.basis_payload["basis"].to(device=latent.device, dtype=latent.dtype)
        mean = self.basis_payload["mean"].to(device=latent.device, dtype=latent.dtype)
        basis_mode = self.basis_payload.get("ttlc_mode")
        if basis_mode is not None and basis_mode != self.codec.ttlc_mode:
            raise ValueError(
                f"TTC basis mode mismatch: basis was extracted with ttlc_mode={basis_mode}, "
                f"but current eval uses ttlc_mode={self.codec.ttlc_mode}."
            )
        if basis.shape[0] != latent.shape[-1]:
            raise ValueError(
                f"TTC basis latent dimension mismatch: basis={tuple(basis.shape)} latent={tuple(latent.shape)}."
            )
        if mean.shape[0] != latent.shape[-1]:
            raise ValueError(
                f"TTC mean latent dimension mismatch: mean={tuple(mean.shape)} latent={tuple(latent.shape)}."
            )
        return basis
