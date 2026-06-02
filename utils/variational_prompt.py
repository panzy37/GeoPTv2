from __future__ import annotations

import hashlib
import os
from typing import Optional

import torch
import torch.nn.functional as F

from utils.graph_build import build_knn_graph, select_subsample_indices
from utils.local_grad import estimate_local_gradient
from utils.prompt_fields import build_heuristic_prompt, canonicalize_dynamics


class VariationalPromptBuilder:
    def __init__(self, dynamics: str, args: Optional[object] = None):
        self.dynamics = canonicalize_dynamics(dynamics)
        if self.dynamics not in {"nasa", "hull"}:
            raise ValueError("Variational prompt currently supports NASA and DTCHull only.")
        self.args = args

        self.k = getattr(args, "var_prompt_k", 8) if args is not None else 8
        self.subsample = getattr(args, "var_prompt_subsample", 512) if args is not None else 512
        self.reg_lambda = getattr(args, "var_prompt_lambda", 0.1) if args is not None else 0.1
        self.sigma = getattr(args, "var_prompt_sigma", 1.0) if args is not None else 1.0
        self.enable_cache = bool(getattr(args, "var_prompt_cache", 0)) if args is not None else False
        self.alpha = float(getattr(args, "var_prompt_alpha", 0.5) if args is not None else 0.5)
        self.alpha = max(0.0, min(1.0, self.alpha))
        self.cache_dir = self._build_cache_dir()
        if self.enable_cache:
            os.makedirs(self.cache_dir, exist_ok=True)

    def __call__(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim == 2:
            cond = cond.unsqueeze(-1)
        manual_prompt = build_heuristic_prompt(x, cond, self.dynamics, self.args)

        prompts = []
        with torch.no_grad():
            for batch_idx in range(x.shape[0]):
                sample_x = x[batch_idx]
                sample_cond = cond[batch_idx]
                sample_manual = manual_prompt[batch_idx]
                cached = self._load_cache(sample_x, sample_cond)
                if cached is None:
                    cached = self._build_prompt(sample_x, sample_cond, sample_manual)
                    self._save_cache(sample_x, sample_cond, cached)
                prompts.append(cached.to(device=sample_x.device, dtype=sample_x.dtype))
        return torch.stack(prompts, dim=0)

    def _build_prompt(self, sample_x: torch.Tensor, sample_cond: torch.Tensor, sample_manual: torch.Tensor) -> torch.Tensor:
        coords = sample_x[:, :3]
        sub_idx = select_subsample_indices(coords.shape[0], self.subsample, coords.device)
        sub_coords = coords[sub_idx]
        sub_features = sample_x[sub_idx]
        source = self._build_source(sub_features, sample_cond)

        _, _, laplacian = build_knn_graph(sub_coords, self.k, self.sigma)
        eye = torch.eye(sub_coords.shape[0], device=sub_coords.device, dtype=sub_coords.dtype)
        phi = torch.linalg.solve(laplacian + self.reg_lambda * eye, source.unsqueeze(-1)).squeeze(-1)

        sub_grad = estimate_local_gradient(sub_coords, phi, self.k, self.sigma)
        full_grad = self._interpolate_field(coords, sub_coords, sub_grad)
        manual_vec = sample_manual[:, :3]
        manual_scalar = sample_manual[:, 3:4]
        scaled_grad = self._match_vector_scale(full_grad, manual_vec)
        blended_vec = manual_vec + self.alpha * (scaled_grad - manual_vec)
        return torch.cat([blended_vec, manual_scalar], dim=-1)

    def _build_source(self, coords: torch.Tensor, sample_cond: torch.Tensor) -> torch.Tensor:
        direction = self._build_direction(sample_cond, coords.device, coords.dtype)
        centered_coords = coords[:, :3] - coords[:, :3].mean(dim=0, keepdim=True)
        directional_coord = centered_coords @ direction
        coord_scale = directional_coord.std().clamp_min(1e-6)
        source = torch.tanh(directional_coord / coord_scale)

        # When sdf/normals are available, enrich b with a near-wall incidence term
        # so the graph solve is driven by more than a global linear ramp.
        if coords.shape[-1] >= 7:
            sdf = coords[:, 3].abs()
            normals = F.normalize(coords[:, 4:7], dim=-1, eps=1e-6)
            incidence = torch.sum(normals * direction.unsqueeze(0), dim=-1)
            sdf_scale = sdf.mean().clamp_min(1e-6)
            wall_weight = torch.exp(-sdf / sdf_scale)
            source = source + 0.25 * incidence * wall_weight

        source = source - source.mean()
        source = source / source.std().clamp_min(1e-6)
        return source

    def _build_direction(self, sample_cond: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        cond_flat = sample_cond.reshape(-1)
        if self.dynamics == "nasa":
            aoa = cond_flat[1]
            return torch.stack(
                [
                    torch.cos(torch.pi * aoa / 180.0),
                    torch.sin(torch.pi * aoa / 180.0),
                    torch.zeros((), device=device, dtype=dtype),
                ]
            ).to(device=device, dtype=dtype)

        angle = cond_flat[0]
        return torch.stack(
            [
                torch.cos(torch.pi * angle / 180.0),
                torch.zeros((), device=device, dtype=dtype),
                torch.sin(torch.pi * angle / 180.0),
            ]
        ).to(device=device, dtype=dtype)

    def _interpolate_field(
        self,
        coords: torch.Tensor,
        support_coords: torch.Tensor,
        support_field: torch.Tensor,
        chunk_size: int = 8192,
    ) -> torch.Tensor:
        outputs = []
        interp_k = max(1, min(self.k, support_coords.shape[0]))
        for start in range(0, coords.shape[0], chunk_size):
            stop = min(start + chunk_size, coords.shape[0])
            query = coords[start:stop]
            dist = torch.cdist(query, support_coords)
            values, indices = torch.topk(dist, k=interp_k, largest=False, dim=-1)
            if self.sigma <= 0:
                sigma_value = values[:, -1:].clamp_min(1e-6)
            else:
                sigma_value = torch.full_like(values[:, :1], float(self.sigma)).clamp_min(1e-6)
            weights = torch.exp(-(values ** 2) / (2.0 * sigma_value ** 2 + 1e-8))
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            sampled = support_field[indices]
            outputs.append((sampled * weights.unsqueeze(-1)).sum(dim=1))
        return torch.cat(outputs, dim=0)

    def _build_cache_dir(self) -> str:
        return os.path.join(
            "./prompt_cache",
            f"{self.dynamics}_v2hybrid_k{self.k}_sub{self.subsample}_lam{self.reg_lambda}_sig{self.sigma}_a{self.alpha}",
        )

    def _match_vector_scale(self, target_vec: torch.Tensor, reference_vec: torch.Tensor) -> torch.Tensor:
        target_norm = target_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        reference_norm = reference_vec.norm(dim=-1, keepdim=True)
        scaled = target_vec / target_norm * reference_norm
        return torch.where(reference_norm > 0.0, scaled, reference_vec)

    def _cache_path(self, sample_x: torch.Tensor, sample_cond: torch.Tensor) -> str:
        digest = hashlib.sha1()
        digest.update(sample_x[:, :3].detach().cpu().contiguous().numpy().tobytes())
        digest.update(sample_cond.detach().cpu().contiguous().numpy().tobytes())
        return os.path.join(self.cache_dir, digest.hexdigest() + ".pt")

    def _load_cache(self, sample_x: torch.Tensor, sample_cond: torch.Tensor) -> torch.Tensor | None:
        if not self.enable_cache:
            return None
        cache_path = self._cache_path(sample_x, sample_cond)
        if not os.path.exists(cache_path):
            return None
        return torch.load(cache_path, map_location="cpu")

    def _save_cache(self, sample_x: torch.Tensor, sample_cond: torch.Tensor, prompt: torch.Tensor) -> None:
        if not self.enable_cache:
            return
        cache_path = self._cache_path(sample_x, sample_cond)
        if os.path.exists(cache_path):
            return
        torch.save(prompt.detach().cpu(), cache_path)
