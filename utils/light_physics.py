from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.graph_build import build_knn_graph, select_subsample_indices
from utils.local_grad import estimate_local_gradient


def _safe_mean(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_tensor(0.0)
    return values.mean()


def _safe_quantile(values: torch.Tensor, q: float) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_tensor(0.0)
    return torch.quantile(values, float(q))


def _farfield_mask(coords: torch.Tensor, margin_ratio: float) -> torch.Tensor:
    coord_min = coords.min(dim=0).values
    coord_max = coords.max(dim=0).values
    extent = (coord_max - coord_min).clamp_min(1e-6)
    margin = float(margin_ratio) * extent
    lower = coords <= (coord_min[None, :] + margin[None, :])
    upper = coords >= (coord_max[None, :] - margin[None, :])
    return (lower | upper).any(dim=-1)


def _section_flux_loss(
    coords: torch.Tensor,
    velocity: torch.Tensor,
    direction: torch.Tensor,
    sections: int,
) -> torch.Tensor:
    if coords.shape[0] < max(16, sections * 4):
        return coords.new_tensor(0.0)
    x = coords[:, 0]
    x_min = x.min()
    x_max = x.max()
    if float((x_max - x_min).abs()) < 1e-6:
        return coords.new_tensor(0.0)
    bins = torch.linspace(x_min, x_max, steps=int(sections) + 1, device=coords.device, dtype=coords.dtype)
    normal_speed = velocity @ direction
    section_fluxes = []
    for idx in range(int(sections)):
        if idx == int(sections) - 1:
            mask = (x >= bins[idx]) & (x <= bins[idx + 1])
        else:
            mask = (x >= bins[idx]) & (x < bins[idx + 1])
        if mask.sum().item() == 0:
            continue
        section_fluxes.append(normal_speed[mask].mean())
    if len(section_fluxes) <= 1:
        return coords.new_tensor(0.0)
    flux = torch.stack(section_fluxes)
    return (flux[1:] - flux[:-1]).pow(2).mean()


def _sample_residual_indices(
    candidate_idx: torch.Tensor,
    scores: torch.Tensor,
    target_count: int,
    high_ratio: float,
    random_ratio: float,
    power: float,
) -> torch.Tensor:
    if candidate_idx.numel() == 0:
        return candidate_idx
    target_count = max(1, min(int(target_count), candidate_idx.numel()))
    scores = (scores + 1e-8).pow(float(power))

    ratio_sum = max(float(high_ratio) + float(random_ratio), 1e-8)
    high_count = int(round(target_count * float(high_ratio) / ratio_sum))
    random_count = int(round(target_count * float(random_ratio) / ratio_sum))
    high_count = min(candidate_idx.numel(), max(0, high_count))
    random_count = max(0, min(candidate_idx.numel() - high_count, random_count))
    if high_count + random_count < target_count:
        high_count = min(candidate_idx.numel(), high_count + (target_count - high_count - random_count))

    selected = []
    if high_count > 0:
        _, top_idx = torch.topk(scores, k=high_count, largest=True)
        selected.append(candidate_idx[top_idx])

    remaining_mask = torch.ones(candidate_idx.numel(), device=candidate_idx.device, dtype=torch.bool)
    if selected:
        picked = torch.unique(torch.cat(selected, dim=0), sorted=False)
        remaining_mask = ~torch.isin(candidate_idx, picked)

    if random_count > 0 and remaining_mask.any():
        remain = candidate_idx[remaining_mask]
        if remain.numel() <= random_count:
            selected.append(remain)
        else:
            rand_perm = torch.randperm(remain.numel(), device=remain.device)[:random_count]
            selected.append(remain[rand_perm])

    if not selected:
        return candidate_idx[:target_count]
    result = torch.unique(torch.cat(selected, dim=0), sorted=False)
    if result.numel() > target_count:
        result = result[:target_count]
    return result


@dataclass
class DWAState:
    ema_prev: Optional[Dict[str, float]] = None
    ema_prevprev: Optional[Dict[str, float]] = None
    weights: Optional[Dict[str, float]] = None
    sup_ema_prev: Optional[float] = None


class EMADynamicWeightAverager:
    def __init__(
        self,
        term_names,
        beta: float = 0.9,
        temperature: float = 2.0,
        target_ratio: float = 1.0,
        min_scale: float = 1e-3,
        max_scale: float = 1e4,
        match_with_lambda: bool = True,
    ):
        self.term_names = list(term_names)
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.target_ratio = float(target_ratio)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.match_with_lambda = bool(match_with_lambda)
        self.state = DWAState(
            weights={name: 1.0 for name in self.term_names}
        )

    def get_weights(self) -> Dict[str, float]:
        return dict(self.state.weights)

    def update(self, raw_term_means: Dict[str, float], sup_mean: float, lambda_value: float = 1.0) -> Dict[str, float]:
        current = {name: float(raw_term_means.get(name, 0.0)) for name in self.term_names}
        current_sup = float(sup_mean)
        if self.state.ema_prev is None:
            ema = current
            sup_ema = current_sup
        else:
            ema = {
                name: self.beta * self.state.ema_prev[name] + (1.0 - self.beta) * current[name]
                for name in self.term_names
            }
            sup_ema = self.beta * float(self.state.sup_ema_prev) + (1.0 - self.beta) * current_sup

        if self.state.ema_prev is None or self.state.ema_prevprev is None:
            dwa_weights = {name: 1.0 for name in self.term_names}
        else:
            ratios = []
            for name in self.term_names:
                denom = abs(self.state.ema_prevprev[name]) + 1e-8
                ratios.append(self.state.ema_prev[name] / denom)
            ratio_tensor = torch.tensor(ratios, dtype=torch.float32)
            weight_tensor = torch.softmax(ratio_tensor / max(self.temperature, 1e-6), dim=0)
            dwa_weights = {
                name: float(weight_tensor[idx].item()) * len(self.term_names)
                for idx, name in enumerate(self.term_names)
            }

        target = self.target_ratio * sup_ema
        if self.match_with_lambda:
            target = target / max(float(lambda_value), 1e-8)

        effective_weights = {}
        for name in self.term_names:
            raw_scale = target / (abs(ema[name]) + 1e-8)
            raw_scale = min(self.max_scale, max(self.min_scale, raw_scale))
            effective_weights[name] = raw_scale * dwa_weights[name]

        self.state.weights = effective_weights
        if self.state.ema_prev is not None and self.state.ema_prevprev is not None:
            pass

        self.state.ema_prevprev = self.state.ema_prev
        self.state.ema_prev = ema
        self.state.sup_ema_prev = sup_ema
        return self.get_weights()


class FluidLightPhysicsRegularizer(nn.Module):
    def __init__(
        self,
        dynamics: str,
        k: int = 8,
        candidate_size: int = 4096,
        collocation_size: int = 1024,
        sigma: float = 0.0,
        surface_eps: float = 1e-6,
        farfield_margin_ratio: float = 0.08,
        inflow_speed: float = 0.3,
        wake_quantile: float = 0.8,
        flux_sections: int = 4,
        high_ratio: float = 0.7,
        random_ratio: float = 0.3,
        residual_power: float = 1.0,
        score_pde_weight: float = 1.0,
        score_bc_weight: float = 1.0,
        score_sup_weight: float = 0.5,
    ):
        super().__init__()
        self.dynamics = dynamics
        self.k = int(k)
        self.candidate_size = int(candidate_size)
        self.collocation_size = int(collocation_size)
        self.sigma = float(sigma)
        self.surface_eps = float(surface_eps)
        self.farfield_margin_ratio = float(farfield_margin_ratio)
        self.inflow_speed = float(inflow_speed)
        self.wake_quantile = float(wake_quantile)
        self.flux_sections = int(flux_sections)
        self.high_ratio = float(high_ratio)
        self.random_ratio = float(random_ratio)
        self.residual_power = float(residual_power)
        self.score_pde_weight = float(score_pde_weight)
        self.score_bc_weight = float(score_bc_weight)
        self.score_sup_weight = float(score_sup_weight)

    def forward(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        y: Optional[torch.Tensor],
        prompt: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        stats = {
            "pde": out.new_tensor(0.0),
            "bc": out.new_tensor(0.0),
            "glob": out.new_tensor(0.0),
            "sampled_points": out.new_tensor(0.0),
        }
        batch_size = max(1, x.shape[0])
        for b in range(x.shape[0]):
            sample = self._sample_terms(x[b], out[b], None if y is None else y[b], prompt[b])
            for key in stats:
                stats[key] = stats[key] + sample[key]
        return {key: value / float(batch_size) for key, value in stats.items()}

    def _sample_terms(
        self,
        sample_x: torch.Tensor,
        sample_out: torch.Tensor,
        sample_y: Optional[torch.Tensor],
        sample_prompt: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        coords = sample_x[:, :3]
        sdf = sample_x[:, 3]
        normals = F.normalize(sample_x[:, 4:7], dim=-1, eps=1e-6)
        velocity = sample_out[:, 1:4]
        volume_mask = sdf.abs() > self.surface_eps
        surface_mask = ~volume_mask
        far_mask = _farfield_mask(coords, self.farfield_margin_ratio) & volume_mask
        wake_thresh = _safe_quantile(coords[:, 0], self.wake_quantile)
        wake_mask = (coords[:, 0] >= wake_thresh) & volume_mask
        interior_mask = volume_mask & (~far_mask)

        bucket_masks = [interior_mask, surface_mask, far_mask, wake_mask]
        bucket_names = ["interior", "wall", "far", "wake"]
        bucket_candidate = max(16, self.candidate_size // max(1, len(bucket_masks)))
        all_candidates = []
        all_scores = []
        all_names = []

        prompt_dir = F.normalize(sample_prompt[:, :3].mean(dim=0), dim=-1, eps=1e-6)
        target_velocity = self.inflow_speed * prompt_dir[None, :]
        point_sup = None
        if sample_y is not None:
            point_sup = (sample_out - sample_y).abs().mean(dim=-1)

        for bucket_name, bucket_mask in zip(bucket_names, bucket_masks):
            idx = torch.where(bucket_mask)[0]
            if idx.numel() == 0:
                continue
            if idx.numel() > bucket_candidate:
                idx = idx[torch.randperm(idx.numel(), device=idx.device)[:bucket_candidate]]
            scores = sample_out.new_zeros(idx.shape[0])
            if bucket_name != "wall":
                if idx.numel() > max(8, self.k + 1):
                    bucket_coords = coords[idx]
                    bucket_vel = velocity[idx]
                    dist, _, _ = build_knn_graph(bucket_coords, self.k, self.sigma)
                    grad_ux = estimate_local_gradient(bucket_coords, bucket_vel[:, 0], self.k, self.sigma, dist=dist)
                    grad_uy = estimate_local_gradient(bucket_coords, bucket_vel[:, 1], self.k, self.sigma, dist=dist)
                    grad_uz = estimate_local_gradient(bucket_coords, bucket_vel[:, 2], self.k, self.sigma, dist=dist)
                    divergence = (grad_ux[:, 0] + grad_uy[:, 1] + grad_uz[:, 2]).abs()
                    scores = scores + self.score_pde_weight * divergence
            else:
                wall_flux = (velocity[idx] * normals[idx]).sum(dim=-1).abs()
                scores = scores + self.score_bc_weight * wall_flux

            if bucket_name == "far":
                far_err = (velocity[idx] - target_velocity).norm(dim=-1)
                scores = scores + self.score_bc_weight * far_err
            if point_sup is not None:
                scores = scores + self.score_sup_weight * point_sup[idx]

            all_candidates.append(idx)
            all_scores.append(scores)
            all_names.append(bucket_name)

        if not all_candidates:
            zero = sample_out.new_tensor(0.0)
            return {"pde": zero, "bc": zero, "glob": zero, "sampled_points": zero}

        selected = []
        target_per_bucket = max(8, self.collocation_size // max(1, len(all_candidates)))
        for idx, scores in zip(all_candidates, all_scores):
            selected_idx = _sample_residual_indices(
                idx,
                scores,
                target_count=target_per_bucket,
                high_ratio=self.high_ratio,
                random_ratio=self.random_ratio,
                power=self.residual_power,
            )
            if selected_idx.numel() > 0:
                selected.append(selected_idx)

        selected_idx = torch.unique(torch.cat(selected, dim=0), sorted=False)
        sampled_points = selected_idx.numel()
        if sampled_points == 0:
            zero = sample_out.new_tensor(0.0)
            return {"pde": zero, "bc": zero, "glob": zero, "sampled_points": zero}

        selected_coords = coords[selected_idx]
        selected_velocity = velocity[selected_idx]
        selected_sdf = sdf[selected_idx]
        selected_normals = normals[selected_idx]
        selected_prompt = sample_prompt[selected_idx]
        selected_volume = selected_sdf.abs() > self.surface_eps
        selected_surface = ~selected_volume
        selected_far = _farfield_mask(selected_coords, self.farfield_margin_ratio) & selected_volume

        pde_loss = sample_out.new_tensor(0.0)
        if selected_volume.sum().item() > max(8, self.k + 1):
            vol_coords = selected_coords[selected_volume]
            vol_vel = selected_velocity[selected_volume]
            dist, _, _ = build_knn_graph(vol_coords, self.k, self.sigma)
            grad_ux = estimate_local_gradient(vol_coords, vol_vel[:, 0], self.k, self.sigma, dist=dist)
            grad_uy = estimate_local_gradient(vol_coords, vol_vel[:, 1], self.k, self.sigma, dist=dist)
            grad_uz = estimate_local_gradient(vol_coords, vol_vel[:, 2], self.k, self.sigma, dist=dist)
            divergence = grad_ux[:, 0] + grad_uy[:, 1] + grad_uz[:, 2]
            pde_loss = divergence.pow(2).mean()

        wall_loss = sample_out.new_tensor(0.0)
        if selected_surface.any():
            normal_speed = (selected_velocity[selected_surface] * selected_normals[selected_surface]).sum(dim=-1)
            wall_loss = normal_speed.pow(2).mean()

        far_loss = sample_out.new_tensor(0.0)
        if selected_far.any():
            far_target = self.inflow_speed * F.normalize(selected_prompt[selected_far][:, :3], dim=-1, eps=1e-6)
            far_loss = (selected_velocity[selected_far] - far_target).pow(2).mean()
        bc_loss = wall_loss + far_loss

        flux_loss = sample_out.new_tensor(0.0)
        if selected_volume.sum().item() > max(16, self.flux_sections * 4):
            vol_coords = selected_coords[selected_volume]
            vol_vel = selected_velocity[selected_volume]
            flux_loss = _section_flux_loss(vol_coords, vol_vel, prompt_dir, self.flux_sections)

        return {
            "pde": pde_loss,
            "bc": bc_loss,
            "glob": flux_loss,
            "sampled_points": sample_out.new_tensor(float(sampled_points)),
        }


class SurfaceLightPhysicsRegularizer(nn.Module):
    def __init__(
        self,
        dynamics: str,
        k: int = 8,
        candidate_size: int = 4096,
        collocation_size: int = 1024,
        sigma: float = 0.0,
        high_ratio: float = 0.7,
        random_ratio: float = 0.3,
        residual_power: float = 1.0,
        score_sup_weight: float = 1.0,
        score_grad_weight: float = 0.5,
        symmetry_target: str = "output",
        integral_mode: str = "auto",
    ):
        super().__init__()
        self.dynamics = dynamics
        self.k = int(k)
        self.candidate_size = int(candidate_size)
        self.collocation_size = int(collocation_size)
        self.sigma = float(sigma)
        self.high_ratio = float(high_ratio)
        self.random_ratio = float(random_ratio)
        self.residual_power = float(residual_power)
        self.score_sup_weight = float(score_sup_weight)
        self.score_grad_weight = float(score_grad_weight)
        self.symmetry_target = symmetry_target
        self.integral_mode = integral_mode

    def forward(
        self,
        pos: torch.Tensor,
        fx: torch.Tensor,
        cond: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
        hidden: Optional[torch.Tensor],
        mirror_forward_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]],
    ) -> Dict[str, torch.Tensor]:
        stats = {
            "pde": out.new_tensor(0.0),
            "bc": out.new_tensor(0.0),
            "glob": out.new_tensor(0.0),
            "sampled_points": out.new_tensor(0.0),
        }
        batch_size = max(1, pos.shape[0])
        for b in range(pos.shape[0]):
            sample = self._sample_terms(pos[b], fx[b], cond[b:b + 1], out[b], y[b], None if hidden is None else hidden[b], mirror_forward_fn)
            for key in stats:
                stats[key] = stats[key] + sample[key]
        return {key: value / float(batch_size) for key, value in stats.items()}

    def _sample_terms(
        self,
        pos: torch.Tensor,
        fx: torch.Tensor,
        cond: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
        hidden: Optional[torch.Tensor],
        mirror_forward_fn,
    ) -> Dict[str, torch.Tensor]:
        num_points = pos.shape[0]
        base_idx = torch.arange(num_points, device=pos.device)
        if num_points > self.candidate_size:
            base_idx = base_idx[torch.randperm(num_points, device=pos.device)[:self.candidate_size]]
        cand_pos = pos[base_idx]
        cand_out = out[base_idx]
        cand_y = y[base_idx]
        point_error = (cand_out - cand_y).abs().mean(dim=-1)

        scores = self.score_sup_weight * point_error
        if cand_pos.shape[0] > max(8, self.k + 1):
            dist, _, _ = build_knn_graph(cand_pos[:, :3], self.k, self.sigma)
            if cand_out.shape[-1] == 1:
                grad = estimate_local_gradient(cand_pos[:, :3], cand_out[:, 0], self.k, self.sigma, dist=dist)
                scores = scores + self.score_grad_weight * grad.norm(dim=-1)
            else:
                grad_mag = cand_out.new_zeros(cand_out.shape[0])
                for ch in range(cand_out.shape[-1]):
                    grad_ch = estimate_local_gradient(cand_pos[:, :3], cand_out[:, ch], self.k, self.sigma, dist=dist)
                    grad_mag = grad_mag + grad_ch.norm(dim=-1)
                scores = scores + self.score_grad_weight * grad_mag / float(cand_out.shape[-1])

        selected_local = _sample_residual_indices(
            base_idx,
            scores,
            target_count=self.collocation_size,
            high_ratio=self.high_ratio,
            random_ratio=self.random_ratio,
            power=self.residual_power,
        )
        sel_pos = pos[selected_local]
        sel_fx = fx[selected_local]
        sel_out = out[selected_local]
        sel_y = y[selected_local]
        sel_hidden = None if hidden is None else hidden[selected_local]

        smooth_loss = sel_out.new_tensor(0.0)
        if sel_pos.shape[0] > max(8, self.k + 1):
            dist, weights, _ = build_knn_graph(sel_pos[:, :3], self.k, self.sigma)
            smooth_terms = []
            for ch in range(sel_out.shape[-1]):
                diff = sel_out[:, ch : ch + 1] - sel_out[:, ch : ch + 1].transpose(0, 1)
                smooth_terms.append((weights * torch.sqrt(diff.pow(2) + 1e-6)).mean())
            smooth_loss = torch.stack(smooth_terms).mean()

        mirror_pos, mirror_fx, mirror_cond = self._build_mirror_inputs(sel_pos, sel_fx, cond, self.dynamics)
        mirror_out, mirror_hidden = mirror_forward_fn(mirror_pos.unsqueeze(0), mirror_fx.unsqueeze(0), mirror_cond)
        mirror_out = mirror_out[0]
        symmetry_loss = sel_out.new_tensor(0.0)
        if self.symmetry_target == "latent" and sel_hidden is not None and mirror_hidden is not None:
            symmetry_loss = (sel_hidden - mirror_hidden[0]).pow(2).mean()
        else:
            symmetry_loss = (sel_out - mirror_out).pow(2).mean()

        integral_loss = self._integral_consistency(sel_pos, sel_out, sel_y, self.dynamics)
        return {
            "pde": smooth_loss,
            "bc": symmetry_loss,
            "glob": integral_loss,
            "sampled_points": sel_out.new_tensor(float(selected_local.numel())),
        }

    def _integral_consistency(self, pos: torch.Tensor, out: torch.Tensor, y: torch.Tensor, dynamics: str) -> torch.Tensor:
        normals = F.normalize(pos[:, 4:7], dim=-1, eps=1e-6)
        mode = self.integral_mode
        if mode == "auto":
            mode = "force" if dynamics == "nasa" else "channels"

        if mode == "force" and dynamics == "nasa":
            pred_force = (out[:, :1] * normals).mean(dim=0)
            tgt_force = (y[:, :1] * normals).mean(dim=0)
            return (pred_force - tgt_force).pow(2).mean()
        if mode == "force" and out.shape[-1] >= 3 and y.shape[-1] >= 3:
            pred_force = (out[:, :3] * normals).mean(dim=0)
            tgt_force = (y[:, :3] * normals).mean(dim=0)
            return (pred_force - tgt_force).pow(2).mean()
        pred_int = out.mean(dim=0)
        tgt_int = y.mean(dim=0)
        return (pred_int - tgt_int).pow(2).mean()

    @staticmethod
    def _build_mirror_inputs(pos: torch.Tensor, fx: torch.Tensor, cond: torch.Tensor, dynamics: str):
        mirror_pos = pos.clone()
        mirror_fx = fx.clone()
        mirror_pos[:, 2] = -mirror_pos[:, 2]
        mirror_pos[:, 6] = -mirror_pos[:, 6]
        if mirror_fx.shape[-1] >= 7:
            mirror_fx[:, 2] = -mirror_fx[:, 2]
            mirror_fx[:, 6] = -mirror_fx[:, 6]
        mirror_cond = cond.clone()
        if dynamics == "craft" and mirror_cond.shape[-1] >= 3:
            mirror_cond[:, :, 2] = -mirror_cond[:, :, 2]
        return mirror_pos, mirror_fx, mirror_cond


class CrashLightPhysicsRegularizer(nn.Module):
    def __init__(
        self,
        hotspot_quantile: float = 0.9,
        hard_ratio: float = 0.5,
        hotspot_boost: float = 2.0,
        nonneg_floor: float = 0.0,
    ):
        super().__init__()
        self.hotspot_quantile = float(hotspot_quantile)
        self.hard_ratio = float(hard_ratio)
        self.hotspot_boost = float(hotspot_boost)
        self.nonneg_floor = float(nonneg_floor)

    def forward(
        self,
        pos: torch.Tensor,
        fx: torch.Tensor,
        cond: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
        mirror_forward_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]],
    ) -> Dict[str, torch.Tensor]:
        stats = {
            "pde": out.new_tensor(0.0),
            "bc": out.new_tensor(0.0),
            "glob": out.new_tensor(0.0),
            "sampled_points": out.new_tensor(0.0),
        }
        batch_size = max(1, pos.shape[0])
        for b in range(pos.shape[0]):
            sample = self._sample_terms(pos[b], fx[b], cond[b:b + 1], out[b], y[b], mirror_forward_fn)
            for key in stats:
                stats[key] = stats[key] + sample[key]
        return {key: value / float(batch_size) for key, value in stats.items()}

    def _sample_terms(self, pos, fx, cond, out, y, mirror_forward_fn):
        pred = out[:, 0]
        tgt = y[:, 0]
        err = (pred - tgt).abs()
        hotspot_thr = _safe_quantile(tgt, self.hotspot_quantile)
        hard_thr = _safe_quantile(err, max(0.0, 1.0 - self.hard_ratio))
        hotspot_mask = tgt >= hotspot_thr
        hard_mask = err >= hard_thr
        focus_mask = hotspot_mask | hard_mask
        if focus_mask.sum().item() == 0:
            focus_mask = err >= err.mean()
        focus_weights = torch.ones_like(pred[focus_mask])
        if hotspot_mask[focus_mask].any():
            focus_weights = focus_weights + float(self.hotspot_boost) * hotspot_mask[focus_mask].float()
        hotspot_loss = (focus_weights * (pred[focus_mask] - tgt[focus_mask]).pow(2)).mean()

        nonneg_loss = F.relu(self.nonneg_floor - pred).pow(2).mean()

        mirror_pos = pos.clone()
        mirror_fx = fx.clone()
        mirror_pos[:, 2] = -mirror_pos[:, 2]
        mirror_pos[:, 6] = -mirror_pos[:, 6]
        if mirror_fx.shape[-1] >= 7:
            mirror_fx[:, 2] = -mirror_fx[:, 2]
            mirror_fx[:, 6] = -mirror_fx[:, 6]
        mirror_cond = cond.clone()
        if mirror_cond.ndim == 3:
            mirror_cond[:, :, 0] = -mirror_cond[:, :, 0]
        elif mirror_cond.ndim == 2:
            mirror_cond[:, 0] = -mirror_cond[:, 0]
        else:
            raise ValueError("Crash mirror consistency expects cond shaped [B, C] or [B, 1, C].")
        mirror_out, _ = mirror_forward_fn(mirror_pos.unsqueeze(0), mirror_fx.unsqueeze(0), mirror_cond)
        mirror_loss = (pred - mirror_out[0, :, 0]).pow(2).mean()

        return {
            "pde": hotspot_loss,
            "bc": nonneg_loss,
            "glob": mirror_loss,
            "sampled_points": out.new_tensor(float(focus_mask.sum().item())),
        }
