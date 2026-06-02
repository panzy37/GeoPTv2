from typing import Optional, Tuple

import torch

from utils.aircraft_adaptation import craft_prompt_extra


_ALIASES = {
    "Craft": "craft",
    "NASA": "nasa",
    "Hull": "hull",
    "Car": "drivAerml",
    "drivAerML": "drivAerml",
}


def canonicalize_dynamics(dynamics: str) -> str:
    return _ALIASES.get(dynamics, dynamics)


def _expand_cond_to_points(cond: torch.Tensor, num_points: int) -> torch.Tensor:
    if cond.ndim != 3:
        raise ValueError(f"Prompt builders expect cond with shape [B, 1, C] or [B, N, C], got {tuple(cond.shape)}")
    if cond.shape[1] == 1:
        return cond.repeat(1, num_points, 1)
    if cond.shape[1] == num_points:
        return cond
    raise ValueError(
        f"Condition length mismatch: cond has {cond.shape[1]} point slots but x has {num_points} points."
    )


def _craft_prompt(x: torch.Tensor, cond: torch.Tensor, args: Optional[object] = None) -> torch.Tensor:
    b, n, _ = x.shape
    dtype = x.dtype
    device = x.device

    cond_field = _expand_cond_to_points(cond, n)
    aoa = cond_field[:, :, 1:2]
    beta = cond_field[:, :, 2:3]
    mach = cond_field[:, :, 0:1]

    vx = torch.cos(torch.pi * aoa / 180.0) * torch.cos(torch.pi * beta / 180.0)
    vy = torch.sin(torch.pi * aoa / 180.0)
    vz = torch.cos(torch.pi * aoa / 180.0) * torch.sin(torch.pi * beta / 180.0)
    freestream = torch.cat([vx, vy, vz], dim=-1).to(device=device, dtype=dtype)

    mode = getattr(args, "craft_prompt_mode", "legacy") if args is not None else "legacy"
    incidence_scale = getattr(args, "craft_surface_incidence_scale", 0.25) if args is not None else 0.25
    mach_scaled = (mach / 3.0).to(device=device, dtype=dtype)
    extra = craft_prompt_extra(x, freestream, mach_scaled, mode=mode, incidence_scale=incidence_scale)
    return torch.cat([freestream, extra], dim=-1)


def _nasa_prompt(x: torch.Tensor, cond: torch.Tensor, args: Optional[object] = None) -> torch.Tensor:
    b, n, _ = x.shape
    dtype = x.dtype
    device = x.device

    cond_field = _expand_cond_to_points(cond, n)
    aoa = cond_field[:, :, 1:2]
    mach = cond_field[:, :, 0:1]
    vx = torch.cos(torch.pi * aoa / 180.0)
    vy = torch.sin(torch.pi * aoa / 180.0)
    vz = torch.zeros(b, n, 1, device=device, dtype=dtype)
    extra = (mach * 1.6).to(dtype)
    return torch.cat([vx, vy, vz, extra], dim=-1)


def _crash_prompt(x: torch.Tensor, cond: torch.Tensor, args: Optional[object] = None) -> torch.Tensor:
    b, n, _ = x.shape
    dtype = x.dtype
    device = x.device

    cond_field = _expand_cond_to_points(cond, n)
    angle = cond_field[..., :1]
    vx = torch.cos(torch.pi * angle / 180.0)
    vy = torch.zeros(b, n, 1, device=device, dtype=dtype)
    vz = torch.sin(torch.pi * angle / 180.0)
    mode = getattr(args, "crash_prompt_mode", "legacy") if args is not None else "legacy"
    impact_dir = torch.cat([vx, vy, vz], dim=-1)

    x_max = torch.max(x[:, :, 0:1], dim=1, keepdim=True)[0]
    x_min = torch.min(x[:, :, 0:1], dim=1, keepdim=True)[0]
    x_speed = (x[:, :, 0:1] - x_min) / (x_max - x_min + 1e-8)

    centered = x[:, :, :3] - x[:, :, :3].mean(dim=1, keepdim=True)
    proj = torch.sum(centered * impact_dir, dim=-1, keepdim=True)
    proj_abs = torch.amax(torch.abs(proj), dim=1, keepdim=True).clamp_min(1e-6)
    proj_norm = proj / proj_abs

    normals = x[:, :, 4:7] if x.shape[-1] >= 7 else torch.zeros_like(impact_dir)
    normal_norm = torch.norm(normals, dim=-1, keepdim=True).clamp_min(1e-6)
    normal_dir = normals / normal_norm
    normal_impact = torch.sum(normal_dir * impact_dir, dim=-1, keepdim=True)

    if mode == "legacy":
        extra = x_speed * 0.5
    elif mode == "impact_proj":
        extra = 0.5 * (proj_norm + 1.0)
    elif mode == "impact_normal":
        extra = 0.5 * (normal_impact + 1.0)
    elif mode == "impact_hybrid":
        extra = 0.25 * (x_speed + proj_norm + normal_impact + 1.0)
    else:
        raise ValueError(f"Unsupported crash_prompt_mode: {mode}")
    extra = extra.to(dtype)
    return torch.cat([vx, vy, vz, extra], dim=-1)


def _hull_prompt(x: torch.Tensor, cond: torch.Tensor, args: Optional[object] = None) -> torch.Tensor:
    b, n, _ = x.shape
    dtype = x.dtype
    device = x.device

    angle = _expand_cond_to_points(cond, n)
    vx = torch.cos(torch.pi * angle / 180.0)
    vy = torch.zeros(b, n, 1, device=device, dtype=dtype)
    vz = torch.sin(torch.pi * angle / 180.0)
    thr = 0.17428
    mask = (x[:, :, 1] > thr).unsqueeze(-1)
    extra = (0.3 * (~mask).to(dtype)).to(device=device)
    return torch.cat([vx, vy, vz, extra], dim=-1)


def _drivaer_prompt(x: torch.Tensor, cond: torch.Tensor, args: Optional[object] = None) -> torch.Tensor:
    b, n, _ = x.shape
    dtype = x.dtype
    device = x.device
    speed = 0.3
    vx = torch.ones(b, n, 1, device=device, dtype=dtype)
    vy = torch.zeros(b, n, 1, device=device, dtype=dtype)
    vz = torch.zeros(b, n, 1, device=device, dtype=dtype)
    w = torch.ones(b, n, 1, device=device, dtype=dtype) * speed
    mode = getattr(args, "drivaer_prompt_mode", "legacy") if args is not None else "legacy"
    if mode != "legacy":
        coords = x[:, :, :3]
        x_norm = ((coords[:, :, 0:1] + 3.0) / 7.2).clamp(0.0, 1.0)
        x_centered = 2.0 * x_norm - 1.0
        vectors = x[:, :, 4:7] if x.shape[-1] >= 7 else torch.zeros(b, n, 3, device=device, dtype=dtype)
        vectors = torch.nn.functional.normalize(vectors, dim=-1, eps=1e-6)
        flow_dir = torch.cat([vx, vy, vz], dim=-1)
        incidence = torch.sum(vectors * flow_dir, dim=-1, keepdim=True)
        sdf = x[:, :, 3:4] if x.shape[-1] >= 4 else torch.zeros_like(w)
        sdf_s0 = 0.006
        sdf_s95 = 0.429
        log_sdf = torch.log1p(torch.abs(sdf) / sdf_s0) / torch.log1p(
            torch.as_tensor(sdf_s95 / sdf_s0, device=device, dtype=dtype)
        )
        log_sdf = log_sdf.clamp(0.0, 1.5)
        incidence_scale = getattr(args, "drivaer_prompt_incidence_scale", 0.20) if args is not None else 0.20
        streamwise_scale = getattr(args, "drivaer_prompt_streamwise_scale", 0.10) if args is not None else 0.10
        sdf_scale = getattr(args, "drivaer_prompt_sdf_scale", 0.05) if args is not None else 0.05
        if mode == "surface_aware":
            w = w + incidence_scale * incidence
        elif mode == "streamwise":
            w = w + streamwise_scale * x_centered
        elif mode == "hybrid":
            w = w + incidence_scale * incidence + streamwise_scale * x_centered + sdf_scale * log_sdf
        else:
            raise ValueError(f"Unsupported drivaer_prompt_mode: {mode}")
    return torch.cat([vx, vy, vz, w], dim=-1)


_HEURISTIC_BUILDERS = {
    "craft": _craft_prompt,
    "nasa": _nasa_prompt,
    "crash": _crash_prompt,
    "hull": _hull_prompt,
    "drivAerml": _drivaer_prompt,
}


def build_heuristic_prompt(
    x: torch.Tensor,
    cond: torch.Tensor,
    dynamics: str,
    args: Optional[object] = None,
) -> torch.Tensor:
    dynamics = canonicalize_dynamics(dynamics)
    if dynamics not in _HEURISTIC_BUILDERS:
        raise ValueError(f"Unsupported dynamics for heuristic prompt: {dynamics}")
    return _HEURISTIC_BUILDERS[dynamics](x, cond, args)


def _select_anchor_indices(num_points: int, anchor_count: int, device: torch.device) -> torch.Tensor:
    anchor_count = max(4, min(anchor_count, num_points))
    if anchor_count >= num_points:
        return torch.arange(num_points, device=device)
    return torch.linspace(0, num_points - 1, steps=anchor_count, device=device).long()


def _masked_topk_weights(dist: torch.Tensor, topk: int) -> torch.Tensor:
    topk = max(1, min(topk, dist.shape[-1]))
    values, indices = torch.topk(dist, k=topk, largest=False, dim=-1)
    sigma = values[:, -1:].clamp_min(1e-6)
    local_weights = torch.exp(-(values ** 2) / (sigma ** 2 + 1e-8))
    weights = torch.zeros_like(dist)
    weights.scatter_(1, indices, local_weights)
    return weights


def _build_anchor_graph(anchor_coords: torch.Tensor, graph_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    dist = torch.cdist(anchor_coords, anchor_coords)
    weights = _masked_topk_weights(dist, graph_k)
    weights.fill_diagonal_(0.0)
    weights = 0.5 * (weights + weights.transpose(0, 1))
    degree = weights.sum(dim=-1)
    return weights, degree


def _prompt_to_potential_seed(coords: torch.Tensor, base_prompt: torch.Tensor) -> torch.Tensor:
    freestream = base_prompt[:, :3]
    scalar = base_prompt[:, 3:4]
    return torch.sum(coords * freestream, dim=-1, keepdim=True) + scalar


def _solve_anchor_potential(
    anchor_coords: torch.Tensor,
    anchor_seed: torch.Tensor,
    solver: str,
    graph_k: int,
    strength: float,
    steps: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    weights, degree = _build_anchor_graph(anchor_coords, graph_k)
    eye = torch.eye(anchor_coords.shape[0], device=anchor_coords.device, dtype=anchor_coords.dtype)

    if solver in {"graph_diffusion", "screened_poisson"}:
        lap = torch.diag(degree) - weights
        mat = eye + strength * lap
        potential = torch.linalg.solve(mat, anchor_seed)
        return potential, weights

    if solver == "harmonic":
        norm = degree.clamp_min(1e-6)
        potential = anchor_seed
        alpha = 1.0 / (1.0 + strength)
        for _ in range(max(1, steps)):
            neighbor_avg = weights @ potential / norm[:, None]
            potential = alpha * anchor_seed + (1.0 - alpha) * neighbor_avg
        return potential, weights

    raise ValueError(f"Unsupported prompt_field_solver: {solver}")


def _estimate_anchor_gradient(
    anchor_coords: torch.Tensor,
    anchor_potential: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    spatial_dim = anchor_coords.shape[-1]
    eye = torch.eye(spatial_dim, device=anchor_coords.device, dtype=anchor_coords.dtype)
    gradients = []

    for idx in range(anchor_coords.shape[0]):
        local_weights = weights[idx]
        neighbor_mask = local_weights > 0
        if not torch.any(neighbor_mask):
            gradients.append(torch.zeros(spatial_dim, device=anchor_coords.device, dtype=anchor_coords.dtype))
            continue

        delta = anchor_coords[neighbor_mask] - anchor_coords[idx : idx + 1]
        diff = anchor_potential[neighbor_mask] - anchor_potential[idx : idx + 1]
        scaled_weights = torch.sqrt(local_weights[neighbor_mask]).unsqueeze(-1)
        lhs = delta * scaled_weights
        rhs = diff * scaled_weights
        gram = lhs.transpose(0, 1) @ lhs + 1e-4 * eye
        moment = lhs.transpose(0, 1) @ rhs
        gradients.append(torch.linalg.solve(gram, moment).squeeze(-1))

    return torch.stack(gradients, dim=0)


def _interpolate_anchor_field(
    coords: torch.Tensor,
    anchor_coords: torch.Tensor,
    anchor_field: torch.Tensor,
    interp_k: int,
) -> torch.Tensor:
    dist = torch.cdist(coords, anchor_coords)
    interp_weights = _masked_topk_weights(dist, interp_k)
    interp_weights = interp_weights / interp_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return interp_weights @ anchor_field


def _match_vector_scale(target_vec: torch.Tensor, reference_vec: torch.Tensor) -> torch.Tensor:
    target_norm = target_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    reference_norm = reference_vec.norm(dim=-1, keepdim=True)
    scaled = target_vec / target_norm * reference_norm
    return torch.where(reference_norm > 0.0, scaled, reference_vec)


def build_variational_prompt(
    x: torch.Tensor,
    cond: torch.Tensor,
    dynamics: str,
    args: Optional[object] = None,
    base_prompt: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dynamics = canonicalize_dynamics(dynamics)
    if base_prompt is None:
        base_prompt = build_heuristic_prompt(x, cond, dynamics, args)

    solver = getattr(args, "prompt_field_solver", "graph_diffusion") if args is not None else "graph_diffusion"
    anchor_count = getattr(args, "prompt_anchor_count", 128) if args is not None else 128
    graph_k = getattr(args, "prompt_graph_k", 8) if args is not None else 8
    strength = getattr(args, "prompt_diffusion_lambda", 0.5) if args is not None else 0.5
    steps = getattr(args, "prompt_diffusion_steps", 6) if args is not None else 6
    interp_k = getattr(args, "prompt_interp_k", 4) if args is not None else 4
    alpha = getattr(args, "prompt_variational_alpha", 0.15) if args is not None else 0.15
    alpha = float(max(0.0, min(1.0, alpha)))

    with torch.no_grad():
        outputs = []
        for batch_idx in range(x.shape[0]):
            coords = x[batch_idx, :, :3]
            seed_prompt = base_prompt[batch_idx]
            heuristic_vector = seed_prompt[:, :3]
            heuristic_scalar = seed_prompt[:, 3:4]
            anchor_idx = _select_anchor_indices(coords.shape[0], anchor_count, coords.device)
            anchor_coords = coords[anchor_idx]
            anchor_seed = _prompt_to_potential_seed(coords, seed_prompt)[anchor_idx]

            solved_anchor_potential, anchor_weights = _solve_anchor_potential(
                anchor_coords=anchor_coords,
                anchor_seed=anchor_seed,
                solver=solver,
                graph_k=graph_k,
                strength=strength,
                steps=steps,
            )
            solved_anchor_gradient = _estimate_anchor_gradient(
                anchor_coords=anchor_coords,
                anchor_potential=solved_anchor_potential,
                weights=anchor_weights,
            )

            full_gradient = _interpolate_anchor_field(
                coords=coords,
                anchor_coords=anchor_coords,
                anchor_field=solved_anchor_gradient,
                interp_k=interp_k,
            )
            scaled_gradient = _match_vector_scale(full_gradient, heuristic_vector)
            blended_vector = heuristic_vector + alpha * (scaled_gradient - heuristic_vector)
            outputs.append(torch.cat([blended_vector, heuristic_scalar], dim=-1))
    return torch.stack(outputs, dim=0)


def build_prompt_field(
    x: torch.Tensor,
    cond: torch.Tensor,
    dynamics: str,
    args: Optional[object] = None,
) -> torch.Tensor:
    mode = getattr(args, "prompt_field_mode", "heuristic") if args is not None else "heuristic"
    heuristic_prompt = build_heuristic_prompt(x, cond, dynamics, args)
    if mode == "heuristic":
        return heuristic_prompt
    if mode == "variational":
        return build_variational_prompt(x, cond, dynamics, args, base_prompt=heuristic_prompt)
    if mode == "hybrid":
        variational_prompt = build_variational_prompt(x, cond, dynamics, args, base_prompt=heuristic_prompt)
        alpha = getattr(args, "prompt_hybrid_alpha", 0.5) if args is not None else 0.5
        alpha = float(max(0.0, min(1.0, alpha)))
        return (1.0 - alpha) * heuristic_prompt + alpha * variational_prompt
    raise ValueError(f"Unsupported prompt_field_mode: {mode}")
