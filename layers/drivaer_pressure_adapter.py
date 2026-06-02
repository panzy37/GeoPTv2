import torch
import torch.nn as nn
import torch.nn.functional as F


class PressureSafeDrivAerAdapter(nn.Module):
    """Small output-side adapter for DrivAerML pressure calibration.

    The module is intentionally conservative: it starts as an exact identity,
    only changes pressure by default, and separates surface/volume regions so
    the zero surface-velocity labels are not disturbed.
    """

    REGION_NAMES = (
        "surface_front",
        "surface_body",
        "surface_rear",
        "volume_wake",
        "volume_near",
        "volume_far",
    )

    def __init__(
        self,
        hidden_dim: int,
        adapter_hidden_dim: int = 64,
        case_token_dim: int = 64,
        use_case_token: bool = False,
        use_residual: bool = False,
        use_velocity: bool = False,
        head_mode: str = "shared",
        detach_baseline: bool = False,
        surface_eps: float = 1e-6,
        wake_x_norm_threshold: float = 0.62,
        near_sdf_threshold: float = 0.35,
        sdf_scale: float = 0.006,
        sdf95: float = 0.429,
        pressure_scale: float = 500.0,
        residual_scale: float = 100.0,
        velocity_scale: float = 20.0,
        scale_max: float = 0.01,
        bias_scale: float = 10.0,
        surface_gamma_max: float = 0.05,
        volume_gamma_max: float = 0.10,
        velocity_gamma_max: float = 0.05,
        local_stat_mode: str = "region",
        local_stat_k: int = 16,
        local_stat_candidate_size: int = 4096,
        local_stat_chunk_size: int = 512,
    ):
        super().__init__()
        if head_mode not in {"shared", "surface_volume", "region"}:
            raise ValueError("head_mode must be one of ['shared', 'surface_volume', 'region'].")
        if local_stat_mode not in {"region", "knn"}:
            raise ValueError("local_stat_mode must be one of ['region', 'knn'].")

        self.hidden_dim = int(hidden_dim)
        self.adapter_hidden_dim = int(adapter_hidden_dim)
        self.case_token_dim = int(case_token_dim)
        self.use_case_token = bool(use_case_token)
        self.use_residual = bool(use_residual)
        self.use_velocity = bool(use_velocity)
        self.head_mode = head_mode
        self.detach_baseline = bool(detach_baseline)
        self.surface_eps = float(surface_eps)
        self.wake_x_norm_threshold = float(wake_x_norm_threshold)
        self.near_sdf_threshold = float(near_sdf_threshold)
        self.sdf_scale = float(sdf_scale)
        self.sdf95 = float(sdf95)
        self.pressure_scale = float(pressure_scale)
        self.residual_scale = float(residual_scale)
        self.velocity_scale = float(velocity_scale)
        self.scale_max = float(scale_max)
        self.bias_scale = float(bias_scale)
        self.surface_gamma_max = float(surface_gamma_max)
        self.volume_gamma_max = float(volume_gamma_max)
        self.velocity_gamma_max = float(velocity_gamma_max)
        self.local_stat_mode = str(local_stat_mode)
        self.local_stat_k = int(local_stat_k)
        self.local_stat_candidate_size = int(local_stat_candidate_size)
        self.local_stat_chunk_size = int(local_stat_chunk_size)
        self.num_regions = len(self.REGION_NAMES)

        # Implements g_case = Pool_{surface} MLP([xbar, n, n.e1, |y|, z]).
        self.case_point_encoder = nn.Sequential(
            nn.Linear(9, adapter_hidden_dim),
            nn.GELU(),
            nn.Linear(adapter_hidden_dim, case_token_dim),
        )
        self.case_norm = nn.LayerNorm(case_token_dim)

        if self.use_case_token:
            self.affine_head = nn.Sequential(
                nn.LayerNorm(case_token_dim),
                nn.Linear(case_token_dim, adapter_hidden_dim),
                nn.GELU(),
                nn.Linear(adapter_hidden_dim, self.num_regions * 2),
            )
            nn.init.zeros_(self.affine_head[-1].weight)
            nn.init.zeros_(self.affine_head[-1].bias)
            self.region_scale_raw = None
            self.region_bias_raw = None
        else:
            self.affine_head = None
            self.region_scale_raw = nn.Parameter(torch.zeros(self.num_regions))
            self.region_bias_raw = nn.Parameter(torch.zeros(self.num_regions))

        self.hidden_norm = nn.LayerNorm(hidden_dim)
        residual_input_dim = hidden_dim + case_token_dim + 15
        self.residual_base = nn.Sequential(
            nn.LayerNorm(residual_input_dim),
            nn.Linear(residual_input_dim, adapter_hidden_dim),
            nn.GELU(),
            nn.Linear(adapter_hidden_dim, adapter_hidden_dim),
            nn.GELU(),
        )
        if head_mode == "shared":
            self.residual_head = nn.Linear(adapter_hidden_dim, 1)
            nn.init.zeros_(self.residual_head.weight)
            nn.init.zeros_(self.residual_head.bias)
            self.residual_heads = None
        elif head_mode == "surface_volume":
            self.residual_head = None
            self.residual_heads = nn.ModuleList([nn.Linear(adapter_hidden_dim, 1) for _ in range(2)])
            for head in self.residual_heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        else:
            self.residual_head = None
            self.residual_heads = nn.ModuleList([nn.Linear(adapter_hidden_dim, 1) for _ in range(self.num_regions)])
            for head in self.residual_heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        self.velocity_head = nn.Sequential(
            nn.LayerNorm(residual_input_dim),
            nn.Linear(residual_input_dim, adapter_hidden_dim),
            nn.GELU(),
            nn.Linear(adapter_hidden_dim, 3),
        )
        nn.init.zeros_(self.velocity_head[-1].weight)
        nn.init.zeros_(self.velocity_head[-1].bias)

    def _normalized_geometry(self, pos: torch.Tensor):
        coords = pos[..., :3]
        coord_min = coords.amin(dim=1, keepdim=True)
        coord_max = coords.amax(dim=1, keepdim=True)
        coord_span = (coord_max - coord_min).clamp_min(1e-6)
        coord_norm = (coords - coord_min) / coord_span
        x_norm = coord_norm[..., 0:1]
        y_centered = coord_norm[..., 1:2] - 0.5
        z_norm = coord_norm[..., 2:3]

        sdf = pos[..., 3:4].abs()
        denom = torch.log1p(sdf.new_tensor(self.sdf95 / max(self.sdf_scale, 1e-12))).clamp_min(1e-6)
        log_sdf = torch.log1p(sdf / max(self.sdf_scale, 1e-12)) / denom
        log_sdf = log_sdf.clamp(0.0, 1.5)
        vectors = F.normalize(pos[..., 4:7], dim=-1, eps=1e-6)
        return coord_norm, x_norm, y_centered, z_norm, log_sdf, vectors

    def _region_masks(self, pos: torch.Tensor):
        coord_norm, x_norm, _, _, log_sdf, _ = self._normalized_geometry(pos)
        del coord_norm
        surface = (pos[..., 3:4].abs() <= self.surface_eps).to(dtype=pos.dtype)
        volume = 1.0 - surface

        s_front = surface * (x_norm < 0.35).to(dtype=pos.dtype)
        s_body = surface * ((x_norm >= 0.35) & (x_norm < 0.68)).to(dtype=pos.dtype)
        s_rear = surface * (x_norm >= 0.68).to(dtype=pos.dtype)

        v_wake = volume * (x_norm > self.wake_x_norm_threshold).to(dtype=pos.dtype)
        v_near = volume * (1.0 - v_wake) * (log_sdf < self.near_sdf_threshold).to(dtype=pos.dtype)
        v_far = volume * (1.0 - v_wake) * (1.0 - (log_sdf < self.near_sdf_threshold).to(dtype=pos.dtype))

        masks = torch.cat([s_front, s_body, s_rear, v_wake, v_near, v_far], dim=-1)
        return masks, surface, volume, x_norm, log_sdf

    @staticmethod
    def _masked_mean(features: torch.Tensor, mask: torch.Tensor):
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (features * mask).sum(dim=1) / denom

    @staticmethod
    def _masked_max(features: torch.Tensor, mask: torch.Tensor):
        neg = torch.finfo(features.dtype).min
        values = features.masked_fill(mask <= 0, neg)
        max_values = values.amax(dim=1)
        fallback = features.mean(dim=1)
        has_any = (mask.sum(dim=1) > 0).expand_as(max_values)
        return torch.where(has_any, max_values, fallback)

    def _case_token(self, pos: torch.Tensor, surface: torch.Tensor):
        coord_norm, _, y_centered, z_norm, _, vectors = self._normalized_geometry(pos)
        flow = pos.new_tensor([1.0, 0.0, 0.0]).view(1, 1, 3)
        incidence = (vectors * flow).sum(dim=-1, keepdim=True)
        point_features = torch.cat(
            [
                coord_norm,
                vectors,
                incidence,
                y_centered.abs(),
                z_norm,
            ],
            dim=-1,
        )
        point_token = self.case_point_encoder(point_features)
        token = self.case_norm(self._masked_mean(point_token, surface))
        if not self.use_case_token:
            token = token.new_zeros(token.shape)
        return token

    def _region_pressure_stats(self, p0: torch.Tensor, masks: torch.Tensor):
        p = p0.squeeze(-1)
        counts = masks.sum(dim=1).clamp_min(1.0)
        mean_r = (masks * p.unsqueeze(-1)).sum(dim=1) / counts
        centered = p.unsqueeze(-1) - mean_r.unsqueeze(1)
        var_r = (masks * centered.pow(2)).sum(dim=1) / counts
        std_r = var_r.clamp_min(1e-12).sqrt()
        mean_i = (masks * mean_r.unsqueeze(1)).sum(dim=-1, keepdim=True)
        std_i = (masks * std_r.unsqueeze(1)).sum(dim=-1, keepdim=True)
        return mean_i, std_i

    def _candidate_indices_from_mask(self, mask: torch.Tensor) -> torch.Tensor:
        idx = torch.nonzero(mask, as_tuple=False).flatten()
        if idx.numel() == 0:
            return torch.arange(mask.shape[0], device=mask.device)
        if self.local_stat_candidate_size <= 0 or self.local_stat_candidate_size >= idx.numel():
            return idx
        target = max(self.local_stat_candidate_size, self.local_stat_k + 1)
        selected = torch.linspace(0, idx.numel() - 1, target, device=mask.device).round().long()
        return torch.unique(idx[selected])

    def _local_pressure_stats_for_mask(
        self,
        coords: torch.Tensor,
        p0: torch.Tensor,
        query_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        mean_out: torch.Tensor,
        std_out: torch.Tensor,
    ) -> None:
        for batch_idx in range(coords.shape[0]):
            q_idx = torch.nonzero(query_mask[batch_idx, :, 0] > 0.5, as_tuple=False).flatten()
            if q_idx.numel() == 0:
                continue
            cand_idx = self._candidate_indices_from_mask(candidate_mask[batch_idx, :, 0] > 0.5)
            if cand_idx.numel() <= 1:
                mean_out[batch_idx, q_idx, 0] = p0[batch_idx, q_idx, 0]
                std_out[batch_idx, q_idx, 0] = 0.0
                continue
            cand_coords = coords[batch_idx, cand_idx]
            cand_p = p0[batch_idx, cand_idx, 0]
            neighbor_k = min(max(self.local_stat_k, 1), cand_idx.numel() - 1)
            for start in range(0, q_idx.numel(), self.local_stat_chunk_size):
                stop = min(start + self.local_stat_chunk_size, q_idx.numel())
                rows = q_idx[start:stop]
                dist = (coords[batch_idx, rows, None, :] - cand_coords[None, :, :]).pow(2).sum(dim=-1)
                self_mask = rows[:, None] == cand_idx[None, :]
                dist = dist.masked_fill(self_mask, float("inf"))
                nn_pos = torch.topk(dist, k=neighbor_k, dim=-1, largest=False).indices
                vals = cand_p[nn_pos]
                mean_out[batch_idx, rows, 0] = vals.mean(dim=-1)
                std_out[batch_idx, rows, 0] = vals.std(dim=-1, unbiased=False)

    def _prediction_pressure_stats(
        self,
        pos: torch.Tensor,
        p0: torch.Tensor,
        masks: torch.Tensor,
        surface: torch.Tensor,
        volume: torch.Tensor,
    ):
        if self.local_stat_mode != "knn":
            return self._region_pressure_stats(p0, masks)
        coord_norm, _, _, _, _, _ = self._normalized_geometry(pos)
        mean_i = p0.new_zeros(p0.shape)
        std_i = p0.new_zeros(p0.shape)
        with torch.no_grad():
            self._local_pressure_stats_for_mask(coord_norm, p0, surface, surface, mean_i, std_i)
            self._local_pressure_stats_for_mask(coord_norm, p0, volume, volume, mean_i, std_i)
        return mean_i, std_i

    def _affine_delta(self, p0: torch.Tensor, masks: torch.Tensor, case_token: torch.Tensor):
        if self.use_case_token:
            affine = self.affine_head(case_token).view(case_token.shape[0], self.num_regions, 2)
            scale_raw = affine[..., 0]
            bias_raw = affine[..., 1]
        else:
            scale_raw = self.region_scale_raw.view(1, self.num_regions).expand(p0.shape[0], -1)
            bias_raw = self.region_bias_raw.view(1, self.num_regions).expand(p0.shape[0], -1)

        scale = self.scale_max * torch.tanh(scale_raw)
        bias = self.bias_scale * torch.tanh(bias_raw)
        delta_by_region = scale.unsqueeze(1) * p0 + bias.unsqueeze(1)
        delta = (masks * delta_by_region).sum(dim=-1, keepdim=True)
        return delta, scale, bias

    def _residual_delta(
        self,
        pos: torch.Tensor,
        hidden: torch.Tensor,
        p0: torch.Tensor,
        masks: torch.Tensor,
        surface: torch.Tensor,
        volume: torch.Tensor,
        x_norm: torch.Tensor,
        log_sdf: torch.Tensor,
        case_token: torch.Tensor,
    ):
        if not self.use_residual and not self.use_velocity:
            zeros_p = p0.new_zeros(p0.shape)
            zeros_u = p0.new_zeros(p0.shape[:-1] + (3,))
            return zeros_p, zeros_u

        coord_norm, _, _, _, _, _ = self._normalized_geometry(pos)
        p_mean, p_std = self._prediction_pressure_stats(pos, p0, masks, surface, volume)
        hidden_input = self.hidden_norm(hidden)
        case_points = case_token.unsqueeze(1).expand(-1, pos.shape[1], -1)
        q = torch.cat(
            [
                hidden_input,
                p0 / self.pressure_scale,
                p_mean / self.pressure_scale,
                p_std / self.pressure_scale,
                coord_norm,
                log_sdf,
                surface,
                volume,
                masks,
                case_points,
            ],
            dim=-1,
        )

        features = self.residual_base(q)
        if self.head_mode == "shared":
            raw_p = self.residual_head(features)
        elif self.head_mode == "surface_volume":
            raw_surface = self.residual_heads[0](features)
            raw_volume = self.residual_heads[1](features)
            raw_p = surface * raw_surface + volume * raw_volume
        else:
            raw_regions = torch.stack([head(features) for head in self.residual_heads], dim=-1).squeeze(-2)
            raw_p = (masks * raw_regions).sum(dim=-1, keepdim=True)

        gamma = surface * self.surface_gamma_max + volume * self.volume_gamma_max
        delta_p = gamma * self.residual_scale * torch.tanh(raw_p) if self.use_residual else p0.new_zeros(p0.shape)

        if self.use_velocity:
            raw_u = self.velocity_head(q)
            delta_u = volume * self.velocity_gamma_max * self.velocity_scale * torch.tanh(raw_u)
        else:
            delta_u = p0.new_zeros(p0.shape[:-1] + (3,))
        return delta_p, delta_u

    def forward(self, pos: torch.Tensor, hidden: torch.Tensor, out: torch.Tensor):
        if out.shape[-1] < 4:
            raise ValueError("PressureSafeDrivAerAdapter expects DrivAerML outputs [p,u,v,w].")

        hidden_in = hidden.detach() if self.detach_baseline else hidden
        out_base = out.detach() if self.detach_baseline else out
        masks, surface, volume, x_norm, log_sdf = self._region_masks(pos)
        case_token = self._case_token(pos, surface)

        p0 = out_base[..., 0:1]
        delta_affine, scale, bias = self._affine_delta(p0, masks, case_token)
        delta_resid, delta_vel = self._residual_delta(
            pos=pos,
            hidden=hidden_in,
            p0=p0,
            masks=masks,
            surface=surface,
            volume=volume,
            x_norm=x_norm,
            log_sdf=log_sdf,
            case_token=case_token,
        )

        delta_p = delta_affine + delta_resid
        delta = out.new_zeros(out.shape)
        delta[..., 0:1] = delta_p
        if self.use_velocity:
            delta[..., 1:4] = delta_vel

        base = out.detach() if self.detach_baseline else out
        adapted = base + delta

        reg = (
            (delta_p / self.pressure_scale).pow(2).mean()
            + (delta[..., 1:4] / max(self.velocity_scale, 1e-6)).pow(2).mean()
        )
        surface_denom = surface.sum().clamp_min(1.0)
        volume_denom = volume.sum().clamp_min(1.0)
        stats = {
            "drivaer_pressure_adapter_reg": reg,
            "drivaer_pressure_adapter_delta_l2": delta_p.pow(2).mean(),
            "drivaer_pressure_adapter_affine_l2": delta_affine.pow(2).mean(),
            "drivaer_pressure_adapter_residual_l2": delta_resid.pow(2).mean(),
            "drivaer_pressure_adapter_surface_delta_l2": (surface * delta_p.pow(2)).sum() / surface_denom,
            "drivaer_pressure_adapter_volume_delta_l2": (volume * delta_p.pow(2)).sum() / volume_denom,
            "drivaer_pressure_adapter_scale_abs": scale.abs().mean(),
            "drivaer_pressure_adapter_bias_abs": bias.abs().mean(),
        }
        if self.use_velocity:
            stats["drivaer_pressure_adapter_velocity_l2"] = delta[..., 1:4].pow(2).mean()
        return adapted, stats
