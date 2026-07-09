from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import math

import torch
import torch.nn as nn

from utils.condition_frame import build_condition_frame, transform_position_features


def _parse_layers(layers: Iterable[int] | str) -> List[int]:
    if isinstance(layers, str):
        return [int(part.strip()) for part in layers.split(",") if part.strip()]
    return [int(layer) for layer in layers]


def _build_dct_matrix(k: int, dtype: torch.dtype) -> torch.Tensor:
    n = torch.arange(k, dtype=dtype)
    r = torch.arange(k, dtype=dtype).unsqueeze(1)
    mat = torch.cos(math.pi * (n + 0.5).unsqueeze(0) * r / float(k))
    mat[0, :] *= math.sqrt(1.0 / float(k))
    if k > 1:
        mat[1:, :] *= math.sqrt(2.0 / float(k))
    return mat


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _build_haar_matrix(k: int, dtype: torch.dtype) -> torch.Tensor:
    if not _is_power_of_two(k):
        raise ValueError("Patch spectral Haar wavelet requires patch_spectral_k to be a power of two.")
    rows = [torch.ones(k, dtype=dtype) / math.sqrt(float(k))]
    levels = int(math.log2(k))
    for level in range(levels):
        blocks = 2**level
        width = k // blocks
        half = width // 2
        scale = 1.0 / math.sqrt(float(width))
        for block in range(blocks):
            row = torch.zeros(k, dtype=dtype)
            start = block * width
            row[start : start + half] = scale
            row[start + half : start + width] = -scale
            rows.append(row)
    return torch.stack(rows, dim=0)


def _make_frequency_adapter(q_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(q_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, q_dim),
    )


class FreqConvMixer(nn.Module):
    """Lightweight frequency-token mixer over the DCT/DWT coefficient axis."""

    def __init__(self, q_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        kernel_size = max(1, int(kernel_size))
        hidden_dim = int(hidden_dim) if int(hidden_dim) > 0 else q_dim * 2
        self.norm = nn.LayerNorm(q_dim)
        self.dw = nn.Conv1d(
            q_dim,
            q_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=q_dim,
        )
        self.pw = nn.Sequential(
            nn.Conv1d(q_dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, q_dim, 1),
        )
        nn.init.zeros_(self.pw[-1].weight)
        nn.init.zeros_(self.pw[-1].bias)

    def forward(self, coeff: torch.Tensor) -> torch.Tensor:
        # coeff: [B, N, R, C]. Mix only along the frequency axis R.
        x = self.norm(coeff).permute(0, 1, 3, 2)
        bsz, n_points, channels, modes = x.shape
        x = x.reshape(bsz * n_points, channels, modes)
        dx = self.dw(x)
        dx = self.pw(dx)
        return dx.reshape(bsz, n_points, channels, modes).permute(0, 1, 3, 2)


def _make_gate(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


def _make_zero_init_head(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    head = nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def _gate_bias_from_init(value: float) -> float:
    value = min(max(float(value), 1e-4), 1.0 - 1e-4)
    return math.log(value / (1.0 - value))


class PatchSpectralAdapter(nn.Module):
    def __init__(
        self,
        dynamics: str,
        hidden_dim: int,
        inject_layers: Iterable[int] | str,
        k: int = 16,
        q_dim: int = 7,
        adapter_hidden_dim: int = 64,
        z_dim: int = 64,
        knn_chunk_size: int = 1024,
        candidate_size: int = 4096,
        surface_eps: float = 1e-6,
        waterline: float = 0.0,
        nasa_stream_eta: float = 0.5,
        hull_stream_weight: float = 1.0,
        hull_waterline_weight: float = 0.5,
        hull_perp_weight: float = 0.5,
        crash_stream_weight: float = 1.0,
        crash_perp_weight: float = 0.3,
        topk_pool: int = 4,
        feature_mode: str = "basic",
        transform_mode: str = "auto",
        low_freq_modes: int = 0,
        output_mode: str = "hidden",
        output_dim: int = 0,
        spec_reg_weight: float = 0.0,
        use_gate: bool = False,
        gate_hidden_dim: int = 0,
        gate_init: float = 0.5,
        use_case_scale: bool = False,
        case_scale_hidden_dim: int = 32,
        use_hotspot_scale: bool = False,
        hotspot_scale_hidden_dim: int = 32,
        use_hotspot_mask: bool = False,
        hotspot_mask_hidden_dim: int = 32,
        hotspot_mask_init: float = 0.9,
        secondary_k: int = 0,
        crash_knn_normal_weight: float = 0.0,
        freq_mixer: str = "mlp",
        freq_mixer_kernel: int = 3,
        use_coeff_stats: bool = False,
    ):
        super().__init__()
        self.dynamics = dynamics
        self.hidden_dim = int(hidden_dim)
        self.inject_layers = _parse_layers(inject_layers)
        self.k = int(k)
        self.q_dim = int(q_dim)
        self.adapter_hidden_dim = int(adapter_hidden_dim)
        self.z_dim = int(z_dim)
        self.knn_chunk_size = int(knn_chunk_size)
        self.candidate_size = int(candidate_size)
        self.surface_eps = float(surface_eps)
        self.waterline = float(waterline)
        self.nasa_stream_eta = float(nasa_stream_eta)
        self.hull_stream_weight = float(hull_stream_weight)
        self.hull_waterline_weight = float(hull_waterline_weight)
        self.hull_perp_weight = float(hull_perp_weight)
        self.crash_stream_weight = float(crash_stream_weight)
        self.crash_perp_weight = float(crash_perp_weight)
        self.topk_pool = int(topk_pool)
        self.feature_mode = str(feature_mode)
        self.transform_mode = str(transform_mode)
        self.low_freq_modes = int(low_freq_modes)
        self.output_mode = str(output_mode)
        self.output_dim = int(output_dim)
        self.spec_reg_weight = float(spec_reg_weight)
        self.use_gate = bool(use_gate)
        self.gate_hidden_dim = int(gate_hidden_dim) if int(gate_hidden_dim) > 0 else self.adapter_hidden_dim
        self.gate_init = float(gate_init)
        self.use_case_scale = bool(use_case_scale)
        self.case_scale_hidden_dim = int(case_scale_hidden_dim)
        self.use_hotspot_scale = bool(use_hotspot_scale)
        self.hotspot_scale_hidden_dim = int(hotspot_scale_hidden_dim)
        self.use_hotspot_mask = bool(use_hotspot_mask)
        self.hotspot_mask_hidden_dim = int(hotspot_mask_hidden_dim)
        self.hotspot_mask_init = float(hotspot_mask_init)
        self.secondary_k = int(secondary_k)
        self.crash_knn_normal_weight = float(crash_knn_normal_weight)
        self.freq_mixer = str(freq_mixer)
        self.freq_mixer_kernel = int(freq_mixer_kernel)
        self.use_coeff_stats = bool(use_coeff_stats)
        self._last_output_residual_stats: Dict[str, torch.Tensor] = {}
        self._last_primary_indices: torch.Tensor | None = None
        self.cond_dim = self._infer_condition_dim(dynamics)
        self.drivaer_sdf_s0 = 0.006
        self.drivaer_sdf_s95 = 0.429
        self._last_drivaer_surface_mask = None
        if self.transform_mode not in {"auto", "dct", "wave", "haar"}:
            raise ValueError("patch_spectral_transform must be one of ['auto', 'dct', 'wave', 'haar'].")
        if self.output_mode not in {"hidden", "output_residual"}:
            raise ValueError("patch_spectral_output_mode must be one of ['hidden', 'output_residual'].")
        if self.freq_mixer not in {"mlp", "conv"}:
            raise ValueError("patch_spectral_freq_mixer must be one of ['mlp', 'conv'].")

        self.register_buffer("dct", _build_dct_matrix(self.k, dtype=torch.float32), persistent=True)
        self.register_buffer("haar", _build_haar_matrix(self.k, dtype=torch.float32), persistent=True)

        self.cond_proj = nn.Sequential(
            nn.Linear(self.cond_dim, self.adapter_hidden_dim),
            nn.GELU(),
            nn.Linear(self.adapter_hidden_dim, self.q_dim),
        )
        self.dct_norm = nn.LayerNorm(self.q_dim)
        self.dct_adapter = _make_frequency_adapter(self.q_dim, self.adapter_hidden_dim)
        self.wave_norm = nn.LayerNorm(self.q_dim)
        self.wave_adapter = _make_frequency_adapter(self.q_dim, self.adapter_hidden_dim)
        self.volume_wave_norm = nn.LayerNorm(self.q_dim)
        self.volume_wave_adapter = _make_frequency_adapter(self.q_dim, self.adapter_hidden_dim)
        if self.freq_mixer == "conv":
            self.dct_freq_mixer = FreqConvMixer(self.q_dim, self.adapter_hidden_dim, self.freq_mixer_kernel)
            self.wave_freq_mixer = FreqConvMixer(self.q_dim, self.adapter_hidden_dim, self.freq_mixer_kernel)
            self.volume_wave_freq_mixer = FreqConvMixer(self.q_dim, self.adapter_hidden_dim, self.freq_mixer_kernel)
            # The mixer output layer is zero-initialized, so a tiny nonzero scale
            # keeps gradients alive while still starting as an almost no-op.
            self.dct_freq_alpha = nn.Parameter(torch.full((1,), 1e-3))
            self.wave_freq_alpha = nn.Parameter(torch.full((1,), 1e-3))
            self.volume_wave_freq_alpha = nn.Parameter(torch.full((1,), 1e-3))
        else:
            self.dct_freq_mixer = None
            self.wave_freq_mixer = None
            self.volume_wave_freq_mixer = None
            self.register_parameter("dct_freq_alpha", None)
            self.register_parameter("wave_freq_alpha", None)
            self.register_parameter("volume_wave_freq_alpha", None)

        self.patch_proj = nn.Sequential(
            nn.LayerNorm(self.q_dim * 3),
            nn.Linear(self.q_dim * 3, self.z_dim),
            nn.GELU(),
            nn.Linear(self.z_dim, self.z_dim),
        )
        self.patch_freq_proj = nn.Sequential(
            nn.LayerNorm(self.q_dim * 7),
            nn.Linear(self.q_dim * 7, self.z_dim),
            nn.GELU(),
            nn.Linear(self.z_dim, self.z_dim),
        )
        self.crash_patch_proj = nn.Sequential(
            nn.LayerNorm(self.q_dim * 4),
            nn.Linear(self.q_dim * 4, self.z_dim),
            nn.GELU(),
            nn.Linear(self.z_dim, self.z_dim),
        )
        if self.output_mode == "output_residual":
            if self.output_dim <= 0:
                raise ValueError("patch_spectral_output_mode=output_residual requires output_dim > 0.")
            self.output_head = nn.Sequential(
                nn.LayerNorm(self.z_dim),
                nn.Linear(self.z_dim, self.z_dim),
                nn.GELU(),
                nn.Linear(self.z_dim, self.output_dim),
            )
            self.output_alpha = nn.Parameter(torch.zeros(1))
            if self.use_gate:
                self.output_gate = _make_gate(
                    self.z_dim + self.hidden_dim,
                    self.gate_hidden_dim,
                    self.output_dim,
                )
            else:
                self.output_gate = None
            if self.use_case_scale:
                self.case_scale_head = _make_zero_init_head(
                    self.z_dim + self.cond_dim,
                    max(8, self.case_scale_hidden_dim),
                    self.output_dim,
                )
            else:
                self.case_scale_head = None
            if self.use_hotspot_scale:
                self.hotspot_scale_head = _make_zero_init_head(
                    self.z_dim + self.hidden_dim,
                    max(8, self.hotspot_scale_hidden_dim),
                    self.output_dim,
                )
            else:
                self.hotspot_scale_head = None
            if self.use_hotspot_mask:
                self.hotspot_mask_head = _make_gate(
                    self.z_dim + self.hidden_dim,
                    max(8, self.hotspot_mask_hidden_dim),
                    self.output_dim,
                )
            else:
                self.hotspot_mask_head = None
        else:
            self.output_head = None
            self.register_parameter("output_alpha", None)
            self.output_gate = None
            self.case_scale_head = None
            self.hotspot_scale_head = None
            self.hotspot_mask_head = None
        if self.output_mode == "output_residual" and self.dynamics == "drivAerml":
            self.drivaer_surface_output_head = nn.Sequential(
                nn.LayerNorm(self.z_dim),
                nn.Linear(self.z_dim, self.z_dim),
                nn.GELU(),
                nn.Linear(self.z_dim, 1),
            )
            self.drivaer_volume_output_head = nn.Sequential(
                nn.LayerNorm(self.z_dim),
                nn.Linear(self.z_dim, self.z_dim),
                nn.GELU(),
                nn.Linear(self.z_dim, self.output_dim),
            )
            self.drivaer_surface_alpha = nn.Parameter(torch.zeros(1))
            self.drivaer_volume_alpha = nn.Parameter(torch.zeros(1))
        else:
            self.drivaer_surface_output_head = None
            self.drivaer_volume_output_head = None
            self.register_parameter("drivaer_surface_alpha", None)
            self.register_parameter("drivaer_volume_alpha", None)
        self.fusions = nn.ModuleDict(
            {
                str(layer_idx): nn.Sequential(
                    nn.LayerNorm(self.hidden_dim + self.z_dim),
                    nn.Linear(self.hidden_dim + self.z_dim, self.hidden_dim),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                )
                for layer_idx in self.inject_layers
            }
        )
        if self.use_gate:
            self.hidden_gates = nn.ModuleDict(
                {
                    str(layer_idx): _make_gate(
                        self.hidden_dim + self.z_dim,
                        self.gate_hidden_dim,
                        self.hidden_dim,
                    )
                    for layer_idx in self.inject_layers
                }
            )
        else:
            self.hidden_gates = nn.ModuleDict()
        self.reset_parameters()

    @staticmethod
    def _infer_condition_dim(dynamics: str) -> int:
        if dynamics == "craft":
            return 3
        if dynamics == "nasa":
            return 2
        if dynamics in {"hull", "crash", "drivAerml"}:
            return 1
        return 1

    def reset_parameters(self) -> None:
        for adapter in [self.dct_adapter, self.wave_adapter, self.volume_wave_adapter]:
            nn.init.constant_(adapter[-1].weight, 0.0)
            nn.init.constant_(adapter[-1].bias, 0.0)
        for mixer in [self.dct_freq_mixer, self.wave_freq_mixer, self.volume_wave_freq_mixer]:
            if mixer is not None:
                nn.init.zeros_(mixer.pw[-1].weight)
                nn.init.zeros_(mixer.pw[-1].bias)
        for alpha in [self.dct_freq_alpha, self.wave_freq_alpha, self.volume_wave_freq_alpha]:
            if alpha is not None:
                nn.init.constant_(alpha, 1e-3)
        for fusion in self.fusions.values():
            nn.init.constant_(fusion[-1].weight, 0.0)
            nn.init.constant_(fusion[-1].bias, 0.0)
        gate_bias = _gate_bias_from_init(self.gate_init)
        for gate in self.hidden_gates.values():
            nn.init.constant_(gate[-1].weight, 0.0)
            nn.init.constant_(gate[-1].bias, gate_bias)
        if self.output_gate is not None:
            nn.init.constant_(self.output_gate[-1].weight, 0.0)
            nn.init.constant_(self.output_gate[-1].bias, gate_bias)
        if self.hotspot_mask_head is not None:
            nn.init.constant_(self.hotspot_mask_head[-1].weight, 0.0)
            nn.init.constant_(self.hotspot_mask_head[-1].bias, _gate_bias_from_init(self.hotspot_mask_init))
        if self.output_head is not None:
            nn.init.xavier_uniform_(self.output_head[-1].weight)
            nn.init.zeros_(self.output_head[-1].bias)
        if self.drivaer_surface_output_head is not None:
            nn.init.zeros_(self.drivaer_surface_output_head[-1].weight)
            nn.init.zeros_(self.drivaer_surface_output_head[-1].bias)
        if self.drivaer_volume_output_head is not None:
            nn.init.zeros_(self.drivaer_volume_output_head[-1].weight)
            nn.init.zeros_(self.drivaer_volume_output_head[-1].bias)
        if self.drivaer_surface_alpha is not None:
            nn.init.constant_(self.drivaer_surface_alpha, 1e-3)
        if self.drivaer_volume_alpha is not None:
            nn.init.constant_(self.drivaer_volume_alpha, 1e-3)

    def _candidate_indices(self, n_points: int, device: torch.device) -> torch.Tensor:
        if self.candidate_size <= 0 or self.candidate_size >= n_points:
            return torch.arange(n_points, device=device)
        target = max(self.candidate_size, self.k)
        idx = torch.linspace(0, n_points - 1, target, device=device).round().long()
        return torch.unique(idx)

    def _candidate_indices_from_mask(self, mask: torch.Tensor) -> torch.Tensor:
        idx = torch.nonzero(mask, as_tuple=False).flatten()
        if idx.numel() == 0:
            return torch.arange(mask.shape[0], device=mask.device)
        if self.candidate_size <= 0 or self.candidate_size >= idx.numel():
            return idx
        target = max(self.candidate_size, self.k)
        selected = torch.linspace(0, idx.numel() - 1, target, device=mask.device).round().long()
        return torch.unique(idx[selected])

    def _rank_metric(self, center_coord: torch.Tensor, candidate_coord: torch.Tensor) -> torch.Tensor:
        rel = candidate_coord[None, :, :] - center_coord[:, None, :]
        stream = rel[:, :, 0].abs()
        perp = rel[:, :, 1:].pow(2).sum(dim=-1).sqrt()
        if self.dynamics == "nasa":
            return stream + self.nasa_stream_eta * perp
        if self.dynamics == "hull":
            waterline_dist = (candidate_coord[None, :, 1] - self.waterline).abs()
            return (
                self.hull_stream_weight * stream
                + self.hull_waterline_weight * waterline_dist
                + self.hull_perp_weight * perp
            )
        if self.dynamics == "drivAerml":
            return self.hull_stream_weight * stream + self.hull_perp_weight * perp
        if self.dynamics == "crash":
            return self.crash_stream_weight * stream + self.crash_perp_weight * perp
        return rel.pow(2).sum(dim=-1)

    def _chunked_knn(
        self,
        coords: torch.Tensor,
        aligned_pos: torch.Tensor | None = None,
        k_override: int | None = None,
    ) -> torch.Tensor:
        bsz, n_points, _ = coords.shape
        patch_k = int(k_override) if k_override is not None and int(k_override) > 0 else self.k
        all_indices = []
        for batch_idx in range(bsz):
            coord = coords[batch_idx]
            candidate_idx = self._candidate_indices(n_points, coord.device)
            candidate_coord = coord[candidate_idx]
            aligned_vectors = None
            candidate_normal = None
            if aligned_pos is not None and aligned_pos.shape[-1] >= 5:
                aligned_vectors = aligned_pos[batch_idx, :, 4:7]
                candidate_normal = aligned_vectors[candidate_idx, :1]
            chunks = []
            for start in range(0, n_points, self.knn_chunk_size):
                stop = min(start + self.knn_chunk_size, n_points)
                row_idx = torch.arange(start, stop, device=coord.device)
                metric = self._rank_metric(coord[start:stop], candidate_coord)
                if (
                    self.dynamics == "crash"
                    and self.crash_knn_normal_weight > 0.0
                    and aligned_vectors is not None
                    and candidate_normal is not None
                ):
                    center_normal = aligned_vectors[start:stop, :1]
                    normal_diff = (candidate_normal[None, :, :] - center_normal[:, None, :]).abs().squeeze(-1)
                    metric = metric + self.crash_knn_normal_weight * normal_diff
                self_mask = row_idx[:, None] == candidate_idx[None, :]
                metric = metric.masked_fill(self_mask, float("inf"))
                neighbor_k = min(max(patch_k - 1, 0), candidate_idx.numel())
                neighbor_idx = torch.topk(metric, k=neighbor_k, dim=-1, largest=False).indices
                neighbor_idx = candidate_idx[neighbor_idx]
                if self.dynamics == "crash" and "streamknn" in self.feature_mode and neighbor_idx.numel() > 0:
                    neighbor_coord = coord[neighbor_idx]
                    rel_x = neighbor_coord[:, :, 0] - coord[start:stop, None, 0]
                    order = torch.argsort(rel_x, dim=-1)
                    neighbor_idx = torch.gather(neighbor_idx, dim=1, index=order)
                indices = torch.cat([row_idx[:, None], neighbor_idx], dim=-1)
                if indices.shape[-1] < patch_k:
                    pad = row_idx[:, None].expand(-1, patch_k - indices.shape[-1])
                    indices = torch.cat([indices, pad], dim=-1)
                chunks.append(indices)
            all_indices.append(torch.cat(chunks, dim=0))
        return torch.stack(all_indices, dim=0)

    def _drivaer_log_sdf(self, sdf: torch.Tensor) -> torch.Tensor:
        denom = math.log1p(self.drivaer_sdf_s95 / self.drivaer_sdf_s0)
        return (torch.log1p(sdf.abs() / self.drivaer_sdf_s0) / denom).clamp(0.0, 1.5)

    def _normalize_drivaer_coords(self, coords: torch.Tensor) -> torch.Tensor:
        offset = coords.new_tensor([3.0, 0.0, 1.5])
        scale = coords.new_tensor([7.2, 2.5, 3.0])
        return (coords + offset) / scale

    def _chunked_drivaer_knn(
        self,
        norm_coords: torch.Tensor,
        scalar: torch.Tensor,
        candidate_mask: torch.Tensor,
        branch: str,
    ) -> torch.Tensor:
        bsz, n_points, _ = norm_coords.shape
        all_indices = []
        log_sdf = self._drivaer_log_sdf(scalar)
        for batch_idx in range(bsz):
            coord = norm_coords[batch_idx]
            sdf_case = log_sdf[batch_idx, :, 0]
            candidate_idx = self._candidate_indices_from_mask(candidate_mask[batch_idx, :, 0])
            candidate_coord = coord[candidate_idx]
            candidate_sdf = sdf_case[candidate_idx]
            chunks = []
            for start in range(0, n_points, self.knn_chunk_size):
                stop = min(start + self.knn_chunk_size, n_points)
                row_idx = torch.arange(start, stop, device=coord.device)
                rel = candidate_coord[None, :, :] - coord[start:stop, None, :]
                stream = rel[:, :, 0].abs()
                perp = rel[:, :, 1:].pow(2).sum(dim=-1).sqrt()
                if branch == "surface":
                    if "streamknn" in self.feature_mode:
                        metric = stream + 0.3 * perp
                    else:
                        metric = rel.pow(2).sum(dim=-1)
                else:
                    sdf_diff = (candidate_sdf[None, :] - sdf_case[start:stop, None]).abs()
                    metric = stream + 0.5 * sdf_diff + 0.3 * perp
                self_mask = row_idx[:, None] == candidate_idx[None, :]
                metric = metric.masked_fill(self_mask, float("inf"))
                neighbor_k = min(max(self.k - 1, 0), candidate_idx.numel())
                neighbor_pos = torch.topk(metric, k=neighbor_k, dim=-1, largest=False).indices
                neighbor_idx = candidate_idx[neighbor_pos]
                if branch == "surface" and neighbor_idx.numel() > 0:
                    neighbor_coord = coord[neighbor_idx]
                    rel_x = neighbor_coord[:, :, 0] - coord[start:stop, None, 0]
                    order = torch.argsort(rel_x, dim=-1)
                    neighbor_idx = torch.gather(neighbor_idx, dim=1, index=order)
                indices = torch.cat([row_idx[:, None], neighbor_idx], dim=-1)
                if indices.shape[-1] < self.k:
                    pad = row_idx[:, None].expand(-1, self.k - indices.shape[-1])
                    indices = torch.cat([indices, pad], dim=-1)
                chunks.append(indices)
            all_indices.append(torch.cat(chunks, dim=0))
        return torch.stack(all_indices, dim=0)

    def _gather_patch(self, value: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        gathered = []
        for batch_idx in range(value.shape[0]):
            gathered.append(value[batch_idx][indices[batch_idx]])
        return torch.stack(gathered, dim=0)

    def _condition_features(self, cond: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if cond.ndim == 3:
            cond_case = cond[:, 0, :]
        elif cond.ndim == 2:
            cond_case = cond
        else:
            raise ValueError("Patch spectral condition expects cond shaped [B, C] or [B, 1, C].")
        cond_case = cond_case.to(device=device, dtype=dtype)
        if cond_case.shape[-1] < self.cond_dim:
            pad = cond_case.new_zeros(cond_case.shape[0], self.cond_dim - cond_case.shape[-1])
            cond_case = torch.cat([cond_case, pad], dim=-1)
        cond_case = cond_case[:, : self.cond_dim]
        if self.dynamics in {"nasa", "craft"}:
            scaled = cond_case.clone()
            if scaled.shape[-1] > 1:
                scaled[:, 1:] = scaled[:, 1:] / 45.0
            return scaled
        if self.dynamics in {"hull", "crash"}:
            return cond_case / 45.0
        return cond_case

    def _raw_condition_features(self, cond: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if cond.ndim == 3:
            cond_case = cond[:, 0, :]
        elif cond.ndim == 2:
            cond_case = cond
        else:
            raise ValueError("Patch spectral condition expects cond shaped [B, C] or [B, 1, C].")
        cond_case = cond_case.to(device=device, dtype=dtype)
        if cond_case.shape[-1] < self.cond_dim:
            pad = cond_case.new_zeros(cond_case.shape[0], self.cond_dim - cond_case.shape[-1])
            cond_case = torch.cat([cond_case, pad], dim=-1)
        return cond_case[:, : self.cond_dim]

    def _pad_q(self, q: torch.Tensor) -> torch.Tensor:
        if q.shape[-1] == self.q_dim:
            return q
        if q.shape[-1] > self.q_dim:
            return q[:, :, :, : self.q_dim]
        pad = q.new_zeros(*q.shape[:-1], self.q_dim - q.shape[-1])
        return torch.cat([q, pad], dim=-1)

    def _patch_components(
        self,
        aligned_pos: torch.Tensor,
        indices: torch.Tensor,
        prompt: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        coords = aligned_pos[:, :, :3]
        scalar = aligned_pos[:, :, 3:4] if aligned_pos.shape[-1] >= 4 else aligned_pos.new_zeros(*coords[:, :, :1].shape)
        vectors = aligned_pos[:, :, 4:7] if aligned_pos.shape[-1] >= 7 else aligned_pos.new_zeros(*coords.shape)
        patch_coords = self._gather_patch(coords, indices)
        patch_scalar = self._gather_patch(scalar, indices)
        patch_vectors = self._gather_patch(vectors, indices)
        if prompt is None:
            patch_prompt = aligned_pos.new_zeros(*patch_coords.shape[:-1], 4)
        else:
            patch_prompt = self._gather_patch(prompt, indices)
        center_coords = coords.unsqueeze(2)
        center_vectors = vectors.unsqueeze(2)
        rel_coords = patch_coords - center_coords
        vector_delta = (patch_vectors - center_vectors).pow(2).sum(dim=-1, keepdim=True).sqrt()
        waterline = (patch_coords[:, :, :, 1:2] <= self.waterline).to(dtype=aligned_pos.dtype)
        surface_mask = (scalar.abs() <= self.surface_eps).to(dtype=aligned_pos.dtype)
        return {
            "coords": coords,
            "scalar": scalar,
            "vectors": vectors,
            "patch_coords": patch_coords,
            "patch_scalar": patch_scalar,
            "patch_vectors": patch_vectors,
            "patch_prompt": patch_prompt,
            "rel_coords": rel_coords,
            "vector_delta": vector_delta,
            "waterline": waterline,
            "surface_mask": surface_mask,
        }

    def _build_q_default(self, parts: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._pad_q(torch.cat([parts["rel_coords"], parts["patch_vectors"], parts["patch_vectors"][:, :, :, :1]], dim=-1))

    def _build_q_nasa(
        self,
        parts: Dict[str, torch.Tensor],
        cond: torch.Tensor,
        raw_parts: Dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        adapter_parts = raw_parts if raw_parts is not None else parts
        cond_raw = self._raw_condition_features(
            cond,
            dtype=parts["patch_vectors"].dtype,
            device=parts["patch_vectors"].device,
        )
        patch_len = parts["patch_coords"].shape[2]
        case_cond = cond_raw[:, None, None, :].expand(-1, parts["patch_coords"].shape[1], patch_len, -1)
        zeros_1 = parts["patch_coords"].new_zeros(*parts["patch_coords"].shape[:-1], 1)
        zeros_3 = parts["patch_coords"].new_zeros(*parts["patch_coords"].shape[:-1], 3)

        if self.feature_mode == "adapter_like":
            return self._pad_q(
                torch.cat([adapter_parts["patch_prompt"], adapter_parts["patch_vectors"], case_cond], dim=-1)
            )
        if self.feature_mode == "adapter_like_coords":
            return self._pad_q(
                torch.cat(
                    [adapter_parts["patch_prompt"], adapter_parts["patch_vectors"], case_cond, parts["rel_coords"]],
                    dim=-1,
                )
            )
        if self.feature_mode == "adapter_basic":
            return self._pad_q(
                torch.cat(
                    [
                        adapter_parts["patch_prompt"],
                        adapter_parts["patch_vectors"],
                        zeros_1,
                        zeros_1,
                        zeros_3,
                        case_cond,
                    ],
                    dim=-1,
                )
            )

        q_basic = [parts["rel_coords"], parts["patch_vectors"], parts["vector_delta"]]
        if self.feature_mode == "basic":
            return self._pad_q(torch.cat(q_basic, dim=-1))

        center_coords = parts["coords"].unsqueeze(2).expand(-1, -1, patch_len, -1)
        if self.feature_mode == "abspos":
            return self._pad_q(torch.cat(q_basic + [center_coords], dim=-1))

        if self.feature_mode == "cp_abs":
            cond_feat = self._condition_features(cond, dtype=parts["patch_vectors"].dtype, device=parts["patch_vectors"].device)
            mach = cond_feat[:, :1].view(-1, 1, 1, 1)
            local_incidence = parts["patch_vectors"][:, :, :, :1] * mach
            streamwise_pos = parts["patch_coords"][:, :, :, :1]
            return self._pad_q(torch.cat(q_basic + [center_coords, streamwise_pos, local_incidence], dim=-1))

        raise ValueError(
            "patch_spectral_feature_mode for NASA must be one of "
            "['basic', 'abspos', 'cp_abs', 'adapter_like', 'adapter_like_coords', 'adapter_basic']."
        )

    def _build_q_hull_surface(self, parts: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._pad_q(torch.cat([parts["rel_coords"], parts["patch_vectors"], parts["waterline"]], dim=-1))

    def _build_q_hull_volume(self, parts: Dict[str, torch.Tensor]) -> torch.Tensor:
        q = torch.cat([parts["patch_scalar"], parts["patch_vectors"], parts["waterline"]], dim=-1)
        return self._pad_q(q)

    def _build_q_drivaer_surface(self, parts: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.feature_mode in {"drivaer_surface_absxyz", "drivaer_absxyz", "drivaer_absxyz_streamknn"}:
            q = torch.cat(
                [
                    parts["patch_vectors"],
                    parts["rel_coords"],
                    parts["patch_coords"],
                ],
                dim=-1,
            )
            return self._pad_q(q)
        if self.feature_mode in {"drivaer_geom", "drivaer_geom_streamknn"}:
            q = torch.cat(
                [
                    parts["patch_vectors"],
                    parts["rel_coords"],
                    parts["patch_coords"],
                    parts["vector_delta"],
                ],
                dim=-1,
            )
            return self._pad_q(q)
        q = torch.cat(
            [
                parts["patch_vectors"],
                parts["rel_coords"],
                parts["patch_coords"][:, :, :, :1],
            ],
            dim=-1,
        )
        return self._pad_q(q)

    def _build_q_drivaer_volume(self, parts: Dict[str, torch.Tensor]) -> torch.Tensor:
        log_sdf = self._drivaer_log_sdf(parts["patch_scalar"])
        if self.feature_mode in {"drivaer_absxyz", "drivaer_absxyz_streamknn"}:
            q = torch.cat(
                [
                    log_sdf,
                    parts["patch_vectors"],
                    parts["patch_vectors"][:, :, :, :1],
                    parts["rel_coords"],
                    parts["patch_coords"],
                ],
                dim=-1,
            )
            return self._pad_q(q)
        if self.feature_mode in {"drivaer_geom", "drivaer_geom_streamknn"}:
            center_log_sdf = self._drivaer_log_sdf(parts["scalar"]).unsqueeze(2)
            delta_log_sdf = log_sdf - center_log_sdf
            q = torch.cat(
                [
                    log_sdf,
                    parts["patch_vectors"],
                    parts["patch_vectors"][:, :, :, :1],
                    parts["rel_coords"],
                    parts["patch_coords"][:, :, :, :1],
                    delta_log_sdf,
                ],
                dim=-1,
            )
            return self._pad_q(q)
        q = torch.cat(
            [
                log_sdf,
                parts["patch_vectors"],
                parts["patch_vectors"][:, :, :, :1],
                parts["rel_coords"],
                parts["patch_coords"][:, :, :, :1],
            ],
            dim=-1,
        )
        return self._pad_q(q)

    def _build_q_crash(self, parts: Dict[str, torch.Tensor]) -> torch.Tensor:
        stream_pos = parts["patch_coords"][:, :, :, :1]
        patch_perp = parts["patch_coords"][:, :, :, 1:].pow(2).sum(dim=-1, keepdim=True).sqrt()
        normal_impact = parts["patch_vectors"][:, :, :, :1]
        prompt_extra = parts["patch_prompt"][:, :, :, 3:4]

        if self.feature_mode == "crash_impact_geom":
            q = torch.cat(
                [
                    parts["rel_coords"],
                    parts["vector_delta"],
                    stream_pos,
                    patch_perp,
                    normal_impact,
                    prompt_extra,
                ],
                dim=-1,
            )
            return self._pad_q(q)

        if self.feature_mode in {"crash_impact_prompt", "crash_impact_prompt_streamknn"}:
            q = torch.cat(
                [
                    parts["rel_coords"],
                    parts["patch_vectors"],
                    parts["vector_delta"],
                    stream_pos,
                    patch_perp,
                    prompt_extra,
                ],
                dim=-1,
            )
            return self._pad_q(q)

        q = torch.cat(
            [
                parts["rel_coords"],
                parts["patch_vectors"][:, :, :, :1],
                parts["vector_delta"],
                parts["patch_coords"][:, :, :, :1],
            ],
            dim=-1,
        )
        return self._pad_q(q)

    def _adapt_coeff(
        self,
        q: torch.Tensor,
        cond: torch.Tensor,
        transform: torch.Tensor,
        norm: nn.LayerNorm,
        adapter: nn.Module,
        freq_mixer: nn.Module | None = None,
        freq_alpha: nn.Parameter | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coeff = torch.einsum("rk,bnkc->bnrc", transform, q)
        cond_feat = self._condition_features(cond, dtype=q.dtype, device=q.device)
        cond_bias = self.cond_proj(cond_feat)[:, None, None, :]
        active_modes = coeff.shape[2]
        if 0 < self.low_freq_modes < active_modes:
            active_modes = self.low_freq_modes
        coeff_active = coeff[:, :, :active_modes, :]

        if freq_mixer is not None and freq_alpha is not None:
            delta_coeff = torch.zeros_like(coeff)
            active_bias = cond_bias.expand(-1, coeff_active.shape[1], active_modes, -1)
            delta_active = torch.tanh(freq_alpha) * freq_mixer(coeff_active + active_bias)
            delta_coeff[:, :, :active_modes, :] = delta_active
        else:
            raw_delta = adapter(norm(coeff) + cond_bias)
            if active_modes < coeff.shape[2]:
                delta_coeff = torch.zeros_like(raw_delta)
                delta_coeff[:, :, :active_modes, :] = raw_delta[:, :, :active_modes, :]
            else:
                delta_coeff = raw_delta
        coeff_out = coeff + delta_coeff
        q_out = torch.einsum("rm,bnrc->bnmc", transform, coeff_out)
        return q_out, delta_coeff, coeff_out[:, :, :active_modes, :]

    def _select_transform(self, default: str, dct: torch.Tensor, haar: torch.Tensor) -> torch.Tensor:
        mode = default if self.transform_mode == "auto" else self.transform_mode
        if mode == "dct":
            return dct
        if mode in {"wave", "haar"}:
            return haar
        raise ValueError(f"Unsupported patch spectral transform mode: {mode}")

    def _select_norm_adapter(
        self,
        default: str,
    ) -> Tuple[nn.LayerNorm, nn.Module, nn.Module | None, nn.Parameter | None]:
        mode = default if self.transform_mode == "auto" else self.transform_mode
        if mode == "dct":
            return self.dct_norm, self.dct_adapter, self.dct_freq_mixer, self.dct_freq_alpha
        if mode in {"wave", "haar"}:
            return self.wave_norm, self.wave_adapter, self.wave_freq_mixer, self.wave_freq_alpha
        raise ValueError(f"Unsupported patch spectral transform mode: {mode}")

    def _pool_standard(self, q_out: torch.Tensor) -> torch.Tensor:
        center = q_out[:, :, 0, :]
        mean = q_out.mean(dim=2)
        max_vals = q_out.max(dim=2).values
        return self.patch_proj(torch.cat([center, mean, max_vals], dim=-1))

    def _pool_with_coeff_stats(self, q_out: torch.Tensor, coeff_low: torch.Tensor) -> torch.Tensor:
        center = q_out[:, :, 0, :]
        mean = q_out.mean(dim=2)
        max_vals = q_out.max(dim=2).values
        freq_mean = coeff_low.mean(dim=2)
        freq_abs_mean = coeff_low.abs().mean(dim=2)
        freq_abs_max = coeff_low.abs().amax(dim=2)
        freq_energy = coeff_low.pow(2).mean(dim=2)
        return self.patch_freq_proj(
            torch.cat(
                [
                    center,
                    mean,
                    max_vals,
                    freq_mean,
                    freq_abs_mean,
                    freq_abs_max,
                    freq_energy,
                ],
                dim=-1,
            )
        )

    def _pool_crash(self, q_out: torch.Tensor) -> torch.Tensor:
        center = q_out[:, :, 0, :]
        mean = q_out.mean(dim=2)
        max_vals = q_out.max(dim=2).values
        topk = min(max(self.topk_pool, 1), q_out.shape[2])
        score = q_out.pow(2).mean(dim=-1)
        topk_idx = torch.topk(score, k=topk, dim=2, largest=True).indices
        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, -1, q_out.shape[-1])
        topk_mean = torch.gather(q_out, dim=2, index=gather_idx).mean(dim=2)
        return self.crash_patch_proj(torch.cat([center, mean, max_vals, topk_mean], dim=-1))

    def output_residual(
        self,
        z: torch.Tensor,
        hidden: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        return_gate: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor | None]:
        self._last_output_residual_stats = {}
        if self.output_head is None or self.output_alpha is None:
            if self.dynamics != "drivAerml":
                raise RuntimeError("PatchSpectralAdapter output_residual called while output_mode != output_residual.")
        if (
            self.dynamics == "drivAerml"
            and self.drivaer_surface_output_head is not None
            and self.drivaer_volume_output_head is not None
            and self.drivaer_surface_alpha is not None
            and self.drivaer_volume_alpha is not None
        ):
            mask = self._last_drivaer_surface_mask
            if mask is None:
                mask = z.new_zeros(*z.shape[:-1], 1)
            mask = mask.to(device=z.device, dtype=z.dtype)
            surface_delta = z.new_zeros(*z.shape[:-1], self.output_dim)
            surface_delta[:, :, :1] = self.drivaer_surface_alpha * self.drivaer_surface_output_head(z)
            volume_delta = self.drivaer_volume_alpha * self.drivaer_volume_output_head(z)
            delta = mask * surface_delta + (1.0 - mask) * volume_delta
            gate = None
            if self.output_gate is not None:
                if hidden is None:
                    hidden = z.new_zeros(*z.shape[:-1], self.hidden_dim)
                gate = torch.sigmoid(self.output_gate(torch.cat([z, hidden], dim=-1)))
                delta = gate * delta
            if return_gate:
                return delta, gate
            return delta
        delta = self.output_alpha * self.output_head(z)
        if self.case_scale_head is not None:
            pooled_z = z.mean(dim=1)
            if cond is not None:
                cond_feat = self._condition_features(cond, dtype=z.dtype, device=z.device)
            else:
                cond_feat = z.new_zeros(z.shape[0], self.cond_dim)
            case_scale = 1.0 + 0.25 * torch.tanh(self.case_scale_head(torch.cat([pooled_z, cond_feat], dim=-1)))
            delta = delta * case_scale.unsqueeze(1)
            self._last_output_residual_stats["patch_spectral_case_scale_mean"] = case_scale.mean().detach()
        if self.hotspot_scale_head is not None:
            if hidden is None:
                hidden = z.new_zeros(*z.shape[:-1], self.hidden_dim)
            hotspot_scale = 1.0 + 0.25 * torch.tanh(self.hotspot_scale_head(torch.cat([z, hidden], dim=-1)))
            delta = delta * hotspot_scale
            self._last_output_residual_stats["patch_spectral_hotspot_scale_mean"] = hotspot_scale.mean().detach()
        if self.hotspot_mask_head is not None:
            if hidden is None:
                hidden = z.new_zeros(*z.shape[:-1], self.hidden_dim)
            hotspot_logits = self.hotspot_mask_head(torch.cat([z, hidden], dim=-1))
            hotspot_logits = hotspot_logits - hotspot_logits.mean(dim=1, keepdim=True)
            hotspot_mask = torch.sigmoid(hotspot_logits + _gate_bias_from_init(self.hotspot_mask_init))
            delta = delta * hotspot_mask
            self._last_output_residual_stats["patch_spectral_hotspot_mask_mean"] = hotspot_mask.mean().detach()
        gate = None
        if self.output_gate is not None:
            if hidden is None:
                hidden = z.new_zeros(*z.shape[:-1], self.hidden_dim)
            gate = torch.sigmoid(self.output_gate(torch.cat([z, hidden], dim=-1)))
            delta = gate * delta
        if return_gate:
            return delta, gate
        return delta

    def encode(
        self,
        pos: torch.Tensor,
        cond: torch.Tensor,
        prompt: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        self._last_primary_indices = None
        rotation = build_condition_frame(cond, self.dynamics, dtype=pos.dtype, device=pos.device)
        aligned_pos = transform_position_features(pos, rotation)
        dct = self.dct.to(device=pos.device, dtype=pos.dtype)
        haar = self.haar.to(device=pos.device, dtype=pos.dtype)

        if self.dynamics == "drivAerml":
            scalar = aligned_pos[:, :, 3:4] if aligned_pos.shape[-1] >= 4 else aligned_pos.new_zeros(*aligned_pos[:, :, :1].shape)
            mask = (scalar.abs() <= self.surface_eps).to(dtype=pos.dtype)
            norm_pos = aligned_pos.clone()
            norm_pos[:, :, :3] = self._normalize_drivaer_coords(aligned_pos[:, :, :3])
            with torch.no_grad():
                surface_indices = self._chunked_drivaer_knn(
                    norm_pos[:, :, :3],
                    scalar,
                    mask > 0.5,
                    branch="surface",
                )
                volume_indices = self._chunked_drivaer_knn(
                    norm_pos[:, :, :3],
                    scalar,
                    mask <= 0.5,
                    branch="volume",
                )
            surface_parts = self._patch_components(norm_pos, surface_indices, prompt=prompt)
            volume_parts = self._patch_components(norm_pos, volume_indices, prompt=prompt)
            q_surface = self._build_q_drivaer_surface(surface_parts)
            q_volume = self._build_q_drivaer_volume(volume_parts)
            q_surface_out, delta_surface, coeff_surface = self._adapt_coeff(
                q_surface,
                cond,
                dct,
                self.dct_norm,
                self.dct_adapter,
                self.dct_freq_mixer,
                self.dct_freq_alpha,
            )
            q_volume_out, delta_volume, coeff_volume = self._adapt_coeff(
                q_volume,
                cond,
                haar,
                self.volume_wave_norm,
                self.volume_wave_adapter,
                self.volume_wave_freq_mixer,
                self.volume_wave_freq_alpha,
            )
            if self.use_coeff_stats:
                z_surface = self._pool_with_coeff_stats(q_surface_out, coeff_surface)
                z_volume = self._pool_with_coeff_stats(q_volume_out, coeff_volume)
            else:
                z_surface = self._pool_standard(q_surface_out)
                z_volume = self._pool_standard(q_volume_out)
            z = mask * z_surface + (1.0 - mask) * z_volume
            self._last_drivaer_surface_mask = mask.detach()
            reg = 0.5 * (delta_surface.pow(2).mean() + delta_volume.pow(2).mean())
            stats = {
                "patch_spectral_reg": reg,
                "patch_spectral_z_norm": z.pow(2).mean().sqrt().detach(),
                "patch_spectral_mode": mask.mean().detach(),
            }
            return z, stats

        with torch.no_grad():
            indices = self._chunked_knn(aligned_pos[:, :, :3], aligned_pos=aligned_pos)
        self._last_primary_indices = indices
        parts = self._patch_components(aligned_pos, indices, prompt=prompt)
        raw_parts = self._patch_components(pos, indices, prompt=prompt)

        if self.dynamics == "nasa":
            q = self._build_q_nasa(parts, cond, raw_parts=raw_parts)
            transform = self._select_transform("dct", dct, haar)
            norm, adapter, freq_mixer, freq_alpha = self._select_norm_adapter("dct")
            q_out, delta_coeff, coeff_low = self._adapt_coeff(
                q,
                cond,
                transform,
                norm,
                adapter,
                freq_mixer,
                freq_alpha,
            )
            z = self._pool_with_coeff_stats(q_out, coeff_low) if self.use_coeff_stats else self._pool_standard(q_out)
            mode_id = pos.new_tensor(1.0)
        elif self.dynamics == "hull":
            q_surface = self._build_q_hull_surface(parts)
            q_volume = self._build_q_hull_volume(parts)
            q_surface_out, delta_surface, coeff_surface = self._adapt_coeff(
                q_surface,
                cond,
                dct,
                self.dct_norm,
                self.dct_adapter,
                self.dct_freq_mixer,
                self.dct_freq_alpha,
            )
            q_volume_out, delta_volume, coeff_volume = self._adapt_coeff(
                q_volume,
                cond,
                haar,
                self.volume_wave_norm,
                self.volume_wave_adapter,
                self.volume_wave_freq_mixer,
                self.volume_wave_freq_alpha,
            )
            if self.use_coeff_stats:
                z_surface = self._pool_with_coeff_stats(q_surface_out, coeff_surface)
                z_volume = self._pool_with_coeff_stats(q_volume_out, coeff_volume)
            else:
                z_surface = self._pool_standard(q_surface_out)
                z_volume = self._pool_standard(q_volume_out)
            mask = parts["surface_mask"]
            z = mask * z_surface + (1.0 - mask) * z_volume
            delta_coeff = 0.5 * (delta_surface.pow(2).mean() + delta_volume.pow(2).mean())
            mode_id = mask.mean().detach()
        elif self.dynamics == "crash":
            q = self._build_q_crash(parts)
            q_out, delta_coeff, coeff_low = self._adapt_coeff(
                q,
                cond,
                haar,
                self.wave_norm,
                self.wave_adapter,
                self.wave_freq_mixer,
                self.wave_freq_alpha,
            )
            z = self._pool_crash(q_out)
            if self.secondary_k > 0 and self.secondary_k != self.k:
                with torch.no_grad():
                    indices_secondary = self._chunked_knn(
                        aligned_pos[:, :, :3],
                        aligned_pos=aligned_pos,
                        k_override=self.secondary_k,
                    )
                parts_secondary = self._patch_components(aligned_pos, indices_secondary, prompt=prompt)
                q_secondary = self._build_q_crash(parts_secondary)
                haar_secondary = _build_haar_matrix(self.secondary_k, dtype=pos.dtype).to(device=pos.device)
                q_secondary_out, delta_coeff_secondary, _ = self._adapt_coeff(
                    q_secondary,
                    cond,
                    haar_secondary,
                    self.wave_norm,
                    self.wave_adapter,
                    self.wave_freq_mixer,
                    self.wave_freq_alpha,
                )
                z_secondary = self._pool_crash(q_secondary_out)
                z = 0.5 * (z + z_secondary)
                delta_coeff = 0.5 * (delta_coeff.pow(2).mean() + delta_coeff_secondary.pow(2).mean())
            mode_id = pos.new_tensor(2.0)
        else:
            q = self._build_q_default(parts)
            q_out, delta_coeff, coeff_low = self._adapt_coeff(
                q,
                cond,
                dct,
                self.dct_norm,
                self.dct_adapter,
                self.dct_freq_mixer,
                self.dct_freq_alpha,
            )
            z = self._pool_with_coeff_stats(q_out, coeff_low) if self.use_coeff_stats else self._pool_standard(q_out)
            mode_id = pos.new_tensor(0.0)

        if torch.is_tensor(delta_coeff) and delta_coeff.ndim > 0:
            reg = delta_coeff.pow(2).mean()
        else:
            reg = delta_coeff
        stats = {
            "patch_spectral_reg": reg,
            "patch_spectral_z_norm": z.pow(2).mean().sqrt().detach(),
            "patch_spectral_mode": mode_id.detach(),
        }
        return z, stats

    def smooth_point_values(self, values: torch.Tensor) -> torch.Tensor:
        """Average point values over the primary patch neighborhood from the latest encode call."""
        if self._last_primary_indices is None:
            raise RuntimeError("Patch neighborhoods are unavailable; call the adapter before smoothing values.")
        if values.shape[:2] != self._last_primary_indices.shape[:2]:
            raise ValueError(
                "Point values and cached patch neighborhoods must share batch/point dimensions: "
                f"values={tuple(values.shape)}, indices={tuple(self._last_primary_indices.shape)}."
            )
        return self._gather_patch(values, self._last_primary_indices).mean(dim=2)

    def point_value_patches(self, values: torch.Tensor, max_centers: int = 0) -> torch.Tensor:
        """Gather values on the latest primary neighborhoods, optionally at evenly sampled centers."""
        if self._last_primary_indices is None:
            raise RuntimeError("Patch neighborhoods are unavailable; call the adapter before gathering values.")
        indices = self._last_primary_indices
        if max_centers > 0 and indices.shape[1] > max_centers:
            centers = torch.linspace(
                0,
                indices.shape[1] - 1,
                steps=max_centers,
                device=indices.device,
            ).round().long()
            indices = indices[:, centers]
        return self._gather_patch(values, indices)

    def forward(
        self,
        pos: torch.Tensor,
        cond: torch.Tensor,
        prompt: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self.encode(pos, cond, prompt=prompt)

    def fuse(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        z: torch.Tensor,
        return_gate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        fusion = self.fusions[str(layer_idx)]
        delta = fusion(torch.cat([hidden, z], dim=-1))
        gate = None
        if str(layer_idx) in self.hidden_gates:
            gate = torch.sigmoid(self.hidden_gates[str(layer_idx)](torch.cat([hidden, z], dim=-1)))
            delta = gate * delta
        if return_gate:
            return hidden + delta, delta, gate
        return hidden + delta, delta
