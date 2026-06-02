from __future__ import annotations

import torch


def consistency_loss(
    pred_full: torch.Tensor,
    pred_view: torch.Tensor,
    view_idx: torch.Tensor,
) -> torch.Tensor:
    """
    Compare the subsampled-view prediction against the aligned subset of the full-view prediction.

    Shapes:
    - pred_full: [B, N, C]
    - pred_view: [B, M, C]
    - view_idx:  [M]
    """
    if pred_full.ndim != 3 or pred_view.ndim != 3:
        raise ValueError("Consistency loss expects predictions shaped [B, N, C].")
    if view_idx.ndim != 1:
        raise ValueError("view_idx must be a 1D index tensor.")

    aligned = pred_full.index_select(1, view_idx)
    if aligned.shape != pred_view.shape:
        raise ValueError(
            f"Consistency alignment mismatch: full-aligned={tuple(aligned.shape)} view={tuple(pred_view.shape)}."
        )
    return (aligned - pred_view).pow(2).mean()


def smoothness_loss(
    pos: torch.Tensor,
    pred: torch.Tensor,
    k: int = 8,
    subsample: int = 1024,
) -> torch.Tensor:
    """
    Local kNN smoothness on a random point subset.

    This is intentionally lightweight for test-time adaptation:
    it samples at most `subsample` points before building a dense kNN graph.
    """
    if pos.ndim != 3 or pred.ndim != 3:
        raise ValueError("Smoothness loss expects pos/pred shaped [B, N, C].")
    if pos.shape[:2] != pred.shape[:2]:
        raise ValueError(f"Smoothness pos/pred mismatch: pos={tuple(pos.shape)} pred={tuple(pred.shape)}.")

    num_points = pos.shape[1]
    if num_points <= 1:
        return pred.new_tensor(0.0)

    sample_count = min(int(subsample), num_points)
    if sample_count <= 1:
        return pred.new_tensor(0.0)
    if sample_count < num_points:
        sample_idx = torch.randperm(num_points, device=pos.device)[:sample_count]
        sample_idx = torch.sort(sample_idx).values
        pos = pos.index_select(1, sample_idx)
        pred = pred.index_select(1, sample_idx)

    coords = pos[:, :, :3]
    dist = torch.cdist(coords, coords)
    max_neighbors = min(int(k), dist.shape[-1] - 1)
    if max_neighbors <= 0:
        return pred.new_tensor(0.0)
    knn = torch.topk(dist, k=max_neighbors + 1, dim=-1, largest=False).indices[:, :, 1:]
    neighbor_pred = _gather_neighbors(pred, knn)
    center_pred = pred[:, :, None, :]
    return (neighbor_pred - center_pred).pow(2).mean()


def proximity_loss(alpha: torch.Tensor) -> torch.Tensor:
    if alpha.ndim != 2:
        raise ValueError(f"Alpha must have shape [B, r], got {tuple(alpha.shape)}.")
    return alpha.pow(2).sum(dim=-1).mean()


def _gather_neighbors(x: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    batch, _, channels = x.shape
    gather_idx = neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, channels)
    expanded = x.unsqueeze(1).expand(batch, x.shape[1], x.shape[1], channels)
    return torch.gather(expanded, 2, gather_idx)
