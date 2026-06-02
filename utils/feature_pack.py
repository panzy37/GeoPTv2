from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping

import torch

from utils.prompt_fields import canonicalize_dynamics


BC_TYPE_DIM = 3
DTCHULL_PHASE_Y_THRESHOLD = 0.17428
ENHANCED_DENSITY_ANCHORS = 32
ENHANCED_DENSITY_K = 4
NASA_ENHANCED_EXTRA_DIM = 7
HULL_ENHANCED_EXTRA_DIM = 7
CRASH_ENHANCED_EXTRA_DIM = 8
DRIVAER_ENHANCED_EXTRA_DIM = 8
HIERARCHICAL_ROLE_TO_GROUPS = {
    "local": ("local",),
    "prompt": ("prompt",),
    "global": ("global",),
    "local_prompt": ("local", "prompt"),
    "prompt_global": ("prompt", "global"),
    "all": ("local", "prompt", "global"),
}


def pack_condition_features(batch: Any, args) -> torch.Tensor:
    """
    Pack per-point condition features into a fixed-order tensor.

    Expected dict-like keys:
    - pos:        [B, N, C_pos]
    - cond:       [B, 1, C_case] or [B, C_case]
    - prompt:     [B, N, 4]
    - normal:     optional [B, N, 3]
    - curvature:  optional [B, N, 1]
    - phase:      optional [B, N, 1]
    - bc_type:    optional [B, N, K]
    - case_cond:  optional [B, N, C_case]
    - prompt_delta: optional [B, N, 4]

    For the current repo, training batches are tuple-like `(pos, fx, cond, y)`.
    The caller should pass a dict with at least `pos`, `cond`, and `prompt` so that
    this helper can stay backward-compatible with future dict-based batches.

    Concatenation order is fixed:
    - basic:
      [prompt_4d, normal_3d, curvature_1d, phase_1d, bc_type_K, case_cond_repeated]
    - compact:
      drop repo-specific zero-filled placeholders and keep only informative groups
    - enhanced:
      [basic_features, engineered_task_features]
    - compact_enhanced:
      [compact_features, engineered_task_features]
    """
    batch_dict = _normalize_batch(batch)
    pos = _require_key(batch_dict, "pos")
    cond = _require_key(batch_dict, "cond")
    prompt = batch_dict.get("prompt")
    if prompt is None:
        prompt = _zeros_like(pos, 4)

    dynamics = canonicalize_dynamics(getattr(args, "dynamics", ""))
    normal = _resolve_normal(batch_dict, pos)
    curvature = _resolve_curvature(batch_dict, pos)
    phase = _resolve_phase(batch_dict, pos, dynamics)
    bc_type = _resolve_bc_type(batch_dict, pos)
    case_cond = _resolve_case_cond(batch_dict, cond, pos.shape[1])
    prompt_delta = _resolve_prompt_delta(batch_dict, pos)
    basic_parts = [prompt, normal, curvature, phase, bc_type, case_cond]
    if bool(getattr(args, "condition_include_prompt_delta", 0)):
        basic_parts.append(prompt_delta)
    basic = torch.cat(basic_parts, dim=-1)

    feature_mode = getattr(args, "condition_feature_mode", "basic")
    if feature_mode == "basic":
        return basic
    compact = _build_compact_features(
        batch_dict=batch_dict,
        pos=pos,
        cond=cond,
        prompt=prompt,
        prompt_delta=prompt_delta,
        dynamics=dynamics,
        args=args,
    )
    if feature_mode == "compact":
        return compact
    if feature_mode not in {"enhanced", "compact_enhanced"}:
        raise ValueError(f"Unsupported condition_feature_mode: {feature_mode}")
    enhanced = _build_enhanced_features(
        pos=pos,
        prompt=prompt,
        cond=cond,
        normal=normal,
        dynamics=dynamics,
        args=args,
    )
    if feature_mode == "compact_enhanced":
        return torch.cat([compact, enhanced], dim=-1)
    return torch.cat([basic, enhanced], dim=-1)


def pack_condition_feature_groups(batch: Any, args) -> Dict[str, torch.Tensor]:
    """
    Build grouped condition features for hierarchical adapter injection.

    Returned groups:
    - local:  raw local geometry and region cues
              [coords_3d, sdf_1d, normal_3d, curvature_1d, phase_1d, bc_type_K]
    - prompt: original GeoPT 4D prompt, optionally concatenated with prompt_delta
    - global: repeated case-level condition

    This keeps the original flat packing untouched while exposing a cleaner
    routing interface for shallow/middle/deep adapters.
    """
    batch_dict = _normalize_batch(batch)
    pos = _require_key(batch_dict, "pos")
    cond = _require_key(batch_dict, "cond")
    prompt = batch_dict.get("prompt")
    if prompt is None:
        prompt = _zeros_like(pos, 4)
    prompt_delta = _resolve_prompt_delta(batch_dict, pos)

    dynamics = canonicalize_dynamics(getattr(args, "dynamics", ""))
    coords = pos[:, :, :3] if pos.shape[-1] >= 3 else _zeros_like(pos, 3)
    sdf = pos[:, :, 3:4] if pos.shape[-1] >= 4 else _zeros_like(pos, 1)
    normal = _resolve_normal(batch_dict, pos)
    curvature = _resolve_curvature(batch_dict, pos)
    phase = _resolve_phase(batch_dict, pos, dynamics)
    bc_type = _resolve_bc_type(batch_dict, pos)
    case_cond = _resolve_case_cond(batch_dict, cond, pos.shape[1])
    local = torch.cat([coords, sdf, normal, curvature, phase, bc_type], dim=-1)
    prompt_group = prompt
    if bool(getattr(args, "condition_include_prompt_delta", 0)):
        prompt_group = torch.cat([prompt, prompt_delta], dim=-1)
    return {
        "local": local,
        "prompt": prompt_group,
        "global": case_cond,
    }


def combine_condition_feature_groups(
    feature_groups: Mapping[str, torch.Tensor],
    role: str,
) -> torch.Tensor:
    if role not in HIERARCHICAL_ROLE_TO_GROUPS:
        raise ValueError(f"Unsupported hierarchical adapter role: {role}")
    group_names = HIERARCHICAL_ROLE_TO_GROUPS[role]
    missing = [name for name in group_names if name not in feature_groups]
    if missing:
        raise KeyError(f"Missing feature groups for role '{role}': {missing}")
    return torch.cat([feature_groups[name] for name in group_names], dim=-1)


def get_hierarchical_condition_dims(
    feature_groups: Mapping[str, torch.Tensor],
    layer_roles: Mapping[int, str],
) -> Dict[int, int]:
    return {
        int(layer_idx): combine_condition_feature_groups(feature_groups, role).shape[-1]
        for layer_idx, role in layer_roles.items()
    }


def resolve_hierarchical_adapter_roles(
    inject_layers: Iterable[int],
    role_spec: str = "",
) -> Dict[int, str]:
    layers = _normalize_inject_layers(inject_layers)
    roles = _auto_hierarchical_adapter_roles(layers)
    if not role_spec:
        return roles

    for item in role_spec.split(","):
        token = item.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(
                "hierarchical_adapter_roles must follow 'layer:role' format, "
                f"got '{token}'."
            )
        layer_text, role = token.split(":", 1)
        layer_idx = int(layer_text.strip())
        role = role.strip()
        if role not in HIERARCHICAL_ROLE_TO_GROUPS:
            raise ValueError(f"Unsupported hierarchical adapter role: {role}")
        if layer_idx not in roles:
            continue
        roles[layer_idx] = role
    return roles


def get_condition_feature_dim(pos: torch.Tensor, cond: torch.Tensor, args) -> int:
    prompt = _zeros_like(pos, 4)
    return pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args).shape[-1]


def repeat_case_cond_to_points(cond: torch.Tensor, num_points: int) -> torch.Tensor:
    if cond.ndim == 2:
        cond = cond.unsqueeze(1)
    return cond.repeat(1, num_points, 1)


def build_phase_feature(pos: torch.Tensor, dynamics: str) -> torch.Tensor:
    if dynamics == "hull":
        phase = (pos[:, :, 1:2] <= DTCHULL_PHASE_Y_THRESHOLD).to(dtype=pos.dtype)
        return phase
    return _zeros_like(pos, 1)


def _build_enhanced_features(
    pos: torch.Tensor,
    prompt: torch.Tensor,
    cond: torch.Tensor,
    normal: torch.Tensor,
    dynamics: str,
    args,
) -> torch.Tensor:
    coords = pos[:, :, :3]
    density = _build_density_proxy(coords)

    if dynamics == "nasa":
        return _build_nasa_enhanced_features(coords, prompt, density)
    if dynamics == "hull":
        return _build_hull_enhanced_features(pos, prompt, normal, density, args)
    if dynamics == "crash":
        return _build_crash_enhanced_features(pos, prompt, normal, density)
    if dynamics == "drivAerml":
        return _build_drivaer_enhanced_features(pos, prompt, normal, density, args)
    return _zeros_like(pos, 0)


def _build_compact_features(
    batch_dict: Dict[str, torch.Tensor],
    pos: torch.Tensor,
    cond: torch.Tensor,
    prompt: torch.Tensor,
    prompt_delta: torch.Tensor,
    dynamics: str,
    args,
) -> torch.Tensor:
    features = [prompt]
    if _normal_available(batch_dict, pos):
        features.append(_resolve_normal(batch_dict, pos))
    if _curvature_available(batch_dict):
        features.append(_resolve_curvature(batch_dict, pos))
    if _phase_available(batch_dict, dynamics):
        features.append(_resolve_phase(batch_dict, pos, dynamics))
    if _bc_type_available(batch_dict):
        features.append(_resolve_bc_type(batch_dict, pos))
    features.append(_resolve_case_cond(batch_dict, cond, pos.shape[1]))
    if bool(getattr(args, "condition_include_prompt_delta", 0)):
        features.append(prompt_delta)
    return torch.cat(features, dim=-1)


def _build_nasa_enhanced_features(
    coords: torch.Tensor,
    prompt: torch.Tensor,
    density: torch.Tensor,
) -> torch.Tensor:
    centered = coords - coords.mean(dim=1, keepdim=True)
    flow_dir = _normalize_vector(prompt[:, :, :3])
    flow_proj = torch.sum(centered * flow_dir, dim=-1, keepdim=True)
    orthogonal = centered - flow_proj * flow_dir
    lateral_radius = torch.norm(orthogonal, dim=-1, keepdim=True)
    coord_radius = torch.norm(centered, dim=-1, keepdim=True)
    return torch.cat([centered, flow_proj, lateral_radius, coord_radius, density], dim=-1)


def _build_hull_enhanced_features(
    pos: torch.Tensor,
    prompt: torch.Tensor,
    normal: torch.Tensor,
    density: torch.Tensor,
    args,
) -> torch.Tensor:
    coords = pos[:, :, :3]
    sdf = pos[:, :, 3:4] if pos.shape[-1] >= 4 else _zeros_like(pos, 1)
    surface_eps = float(getattr(args, "condition_surface_eps", 1e-6))
    wall_mask = (torch.abs(sdf) <= surface_eps).to(dtype=pos.dtype)
    waterline_offset = coords[:, :, 1:2] - DTCHULL_PHASE_Y_THRESHOLD
    below_water = torch.relu(-waterline_offset)
    flow_dir = _normalize_vector(prompt[:, :, :3])
    normal_dir = _normalize_vector(normal)
    normal_flow = torch.sum(normal_dir * flow_dir, dim=-1, keepdim=True)
    tangential_mag = torch.sqrt(torch.clamp(1.0 - normal_flow.pow(2), min=0.0))
    return torch.cat([sdf, wall_mask, waterline_offset, below_water, normal_flow, tangential_mag, density], dim=-1)


def _build_crash_enhanced_features(
    pos: torch.Tensor,
    prompt: torch.Tensor,
    normal: torch.Tensor,
    density: torch.Tensor,
) -> torch.Tensor:
    coords = pos[:, :, :3]
    centered = coords - coords.mean(dim=1, keepdim=True)
    impact_dir = _normalize_vector(prompt[:, :, :3])
    proj = torch.sum(centered * impact_dir, dim=-1, keepdim=True)
    radial = centered - proj * impact_dir
    radial_mag = torch.norm(radial, dim=-1, keepdim=True)
    normal_dir = _normalize_vector(normal)
    normal_impact = torch.sum(normal_dir * impact_dir, dim=-1, keepdim=True)
    tangential_mag = torch.sqrt(torch.clamp(1.0 - normal_impact.pow(2), min=0.0))

    proj_mean = proj.mean(dim=1, keepdim=True)
    proj_std = proj.std(dim=1, keepdim=True).clamp_min(1e-6)
    proj_norm = (proj - proj_mean) / proj_std
    front_mask = (proj_norm >= 0.5).to(dtype=pos.dtype)
    back_mask = (proj_norm <= -0.5).to(dtype=pos.dtype)
    mid_mask = 1.0 - front_mask - back_mask

    return torch.cat(
        [proj_norm, radial_mag, normal_impact, tangential_mag, front_mask, mid_mask, back_mask, density],
        dim=-1,
    )


def _build_drivaer_enhanced_features(
    pos: torch.Tensor,
    prompt: torch.Tensor,
    normal: torch.Tensor,
    density: torch.Tensor,
    args,
) -> torch.Tensor:
    coords = pos[:, :, :3]
    sdf = pos[:, :, 3:4] if pos.shape[-1] >= 4 else _zeros_like(pos, 1)
    surface_eps = float(getattr(args, "condition_surface_eps", 1e-6))
    surface_mask = (torch.abs(sdf) <= surface_eps).to(dtype=pos.dtype)
    volume_mask = 1.0 - surface_mask

    # DrivAerML has strongly skewed volume SDF; compress it so far-field points
    # do not dominate the adapter condition.
    sdf_s0 = 0.006
    sdf_s95 = 0.429
    log_sdf = torch.log1p(torch.abs(sdf) / sdf_s0) / torch.log1p(
        torch.as_tensor(sdf_s95 / sdf_s0, device=pos.device, dtype=pos.dtype)
    )
    log_sdf = log_sdf.clamp(0.0, 1.5)

    x_norm = ((coords[:, :, 0:1] + 3.0) / 7.2).clamp(-1.0, 2.0)
    flow_dir = _normalize_vector(prompt[:, :, :3])
    geom_dir = _normalize_vector(normal)
    normal_flow = torch.sum(geom_dir * flow_dir, dim=-1, keepdim=True)
    tangential_mag = torch.sqrt(torch.clamp(1.0 - normal_flow.pow(2), min=0.0))
    wake_mask = ((x_norm > 0.6).to(dtype=pos.dtype) * volume_mask).clamp(0.0, 1.0)

    return torch.cat(
        [log_sdf, surface_mask, volume_mask, x_norm, normal_flow, tangential_mag, wake_mask, density],
        dim=-1,
    )


def _build_density_proxy(coords: torch.Tensor) -> torch.Tensor:
    anchor_idx = _select_anchor_indices(coords.shape[1], ENHANCED_DENSITY_ANCHORS, coords.device)
    anchor_coords = coords.index_select(1, anchor_idx)
    dist = torch.cdist(coords, anchor_coords)
    k = max(1, min(ENHANCED_DENSITY_K, dist.shape[-1]))
    nearest = torch.topk(dist, k=k, dim=-1, largest=False).values
    mean_dist = nearest.mean(dim=-1, keepdim=True)
    raw_density = 1.0 / mean_dist.clamp_min(1e-6)
    norm = raw_density.mean(dim=1, keepdim=True).clamp_min(1e-6)
    return raw_density / norm


def _normalize_vector(x: torch.Tensor) -> torch.Tensor:
    norm = torch.norm(x, dim=-1, keepdim=True).clamp_min(1e-6)
    return x / norm


def _select_anchor_indices(num_points: int, anchor_count: int, device: torch.device) -> torch.Tensor:
    anchor_count = max(1, min(anchor_count, num_points))
    if anchor_count >= num_points:
        return torch.arange(num_points, device=device)
    return torch.linspace(0, num_points - 1, steps=anchor_count, device=device).long()


def _normalize_inject_layers(inject_layers: Iterable[int]) -> List[int]:
    if isinstance(inject_layers, str):
        inject_layers = [item.strip() for item in inject_layers.split(",") if item.strip()]
    normalized = []
    for layer in inject_layers:
        layer_idx = int(layer)
        if layer_idx not in normalized:
            normalized.append(layer_idx)
    normalized.sort()
    return normalized


def _auto_hierarchical_adapter_roles(layers: List[int]) -> Dict[int, str]:
    if not layers:
        return {}
    if len(layers) == 1:
        return {layers[0]: "all"}
    if len(layers) == 2:
        return {
            layers[0]: "local_prompt",
            layers[1]: "prompt_global",
        }

    first_count = max(1, len(layers) // 3)
    last_count = max(1, len(layers) // 3)
    middle_count = len(layers) - first_count - last_count
    if middle_count <= 0:
        first_count = 1
        last_count = 1
        middle_count = max(0, len(layers) - 2)

    roles: Dict[int, str] = {}
    for idx, layer_idx in enumerate(layers):
        if idx < first_count:
            role = "local_prompt"
        elif idx >= len(layers) - last_count:
            role = "prompt_global"
        else:
            role = "prompt"
        roles[layer_idx] = role
    return roles


def _normalize_batch(batch: Any) -> Dict[str, torch.Tensor]:
    if isinstance(batch, dict):
        return batch
    if isinstance(batch, (tuple, list)):
        if len(batch) < 3:
            raise ValueError("Tuple batch must contain at least (pos, fx, cond).")
        return {
            "pos": batch[0],
            "fx": batch[1],
            "cond": batch[2],
            "y": batch[3] if len(batch) > 3 else None,
        }
    raise TypeError(f"Unsupported batch type for condition feature packing: {type(batch)!r}")


def _require_key(batch_dict: Dict[str, torch.Tensor], key: str) -> torch.Tensor:
    value = batch_dict.get(key)
    if value is None:
        raise KeyError(f"Condition feature packing requires batch['{key}'].")
    return value


def _resolve_normal(batch_dict: Dict[str, torch.Tensor], pos: torch.Tensor) -> torch.Tensor:
    normal = batch_dict.get("normal")
    if normal is not None:
        return normal
    if pos.shape[-1] >= 7:
        return pos[:, :, 4:7]
    return _zeros_like(pos, 3)


def _normal_available(batch_dict: Dict[str, torch.Tensor], pos: torch.Tensor) -> bool:
    return batch_dict.get("normal") is not None or pos.shape[-1] >= 7


def _resolve_curvature(batch_dict: Dict[str, torch.Tensor], pos: torch.Tensor) -> torch.Tensor:
    curvature = batch_dict.get("curvature")
    if curvature is not None:
        return curvature
    return _zeros_like(pos, 1)


def _curvature_available(batch_dict: Dict[str, torch.Tensor]) -> bool:
    return batch_dict.get("curvature") is not None


def _resolve_phase(batch_dict: Dict[str, torch.Tensor], pos: torch.Tensor, dynamics: str) -> torch.Tensor:
    phase = batch_dict.get("phase")
    if phase is not None:
        return phase
    return build_phase_feature(pos, dynamics)


def _phase_available(batch_dict: Dict[str, torch.Tensor], dynamics: str) -> bool:
    return batch_dict.get("phase") is not None or dynamics == "hull"


def _resolve_bc_type(batch_dict: Dict[str, torch.Tensor], pos: torch.Tensor) -> torch.Tensor:
    bc_type = batch_dict.get("bc_type")
    if bc_type is not None:
        return bc_type
    return _zeros_like(pos, BC_TYPE_DIM)


def _bc_type_available(batch_dict: Dict[str, torch.Tensor]) -> bool:
    return batch_dict.get("bc_type") is not None


def _resolve_case_cond(batch_dict: Dict[str, torch.Tensor], cond: torch.Tensor, num_points: int) -> torch.Tensor:
    case_cond = batch_dict.get("case_cond")
    if case_cond is not None:
        return case_cond
    return repeat_case_cond_to_points(cond, num_points)


def _resolve_prompt_delta(batch_dict: Dict[str, torch.Tensor], pos: torch.Tensor) -> torch.Tensor:
    prompt_delta = batch_dict.get("prompt_delta")
    if prompt_delta is not None:
        return prompt_delta
    return _zeros_like(pos, 4)


def _zeros_like(reference: torch.Tensor, channels: int) -> torch.Tensor:
    return torch.zeros(reference.shape[0], reference.shape[1], channels, device=reference.device, dtype=reference.dtype)
