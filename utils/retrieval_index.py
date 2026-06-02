from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _flatten_cond(cond: torch.Tensor) -> torch.Tensor:
    return cond.reshape(cond.shape[0], -1)


def compute_field_stats(y: torch.Tensor) -> torch.Tensor:
    mean = y.mean(dim=1)
    std = y.std(dim=1, unbiased=False)
    ymin = y.amin(dim=1)
    ymax = y.amax(dim=1)
    return torch.cat([mean, std, ymin, ymax], dim=-1)


def _pairwise_hist(coords: torch.Tensor, num_bins: int = 8, max_points: int = 48) -> torch.Tensor | None:
    if num_bins <= 0:
        return None

    coords = coords[:, : min(coords.shape[1], max_points), :]
    dists = torch.cdist(coords, coords)
    triu_idx = torch.triu_indices(dists.shape[1], dists.shape[2], offset=1)
    dists = dists[:, triu_idx[0], triu_idx[1]]

    hists = []
    for case_dists in dists:
        max_val = case_dists.max().item()
        if max_val <= 1e-6:
            hist = torch.zeros(num_bins, dtype=coords.dtype)
            hist[0] = 1.0
        else:
            hist = torch.histc(case_dists, bins=num_bins, min=0.0, max=max_val)
            hist = hist / hist.sum().clamp_min(1e-6)
        hists.append(hist)
    return torch.stack(hists, dim=0)


def compute_geom_stat_embedding(
    pos: torch.Tensor,
    cond: torch.Tensor | None = None,
    pairwise_bins: int = 0,
) -> torch.Tensor:
    pos = pos.float()
    coords = pos[:, :, :3]
    stats = [
        coords.mean(dim=1),
        coords.std(dim=1, unbiased=False),
        coords.amin(dim=1),
        coords.amax(dim=1),
    ]

    extents = coords.amax(dim=1) - coords.amin(dim=1)
    center = coords.mean(dim=1)
    centered = coords - center[:, None, :]
    radius = torch.linalg.norm(centered, dim=-1)
    stats.extend(
        [
            extents,
            radius.mean(dim=1, keepdim=True),
            radius.std(dim=1, unbiased=False, keepdim=True),
        ]
    )

    if pos.shape[-1] > 4:
        aux = pos[:, :, 4:]
        stats.extend(
            [
                aux.mean(dim=1),
                aux.std(dim=1, unbiased=False),
            ]
        )

    pairwise_hist = _pairwise_hist(coords, num_bins=pairwise_bins)
    if pairwise_hist is not None:
        stats.append(pairwise_hist)

    if cond is not None:
        stats.append(_flatten_cond(cond.float()))

    return torch.cat([item.reshape(pos.shape[0], -1) for item in stats], dim=-1)


def compute_hidden_embedding(
    model,
    pos: torch.Tensor,
    fx: torch.Tensor | None,
    batch_size: int = 1,
) -> torch.Tensor:
    model_was_training = model.training
    model.eval()
    embeddings = []

    with torch.no_grad():
        for start in range(0, pos.shape[0], batch_size):
            end = start + batch_size
            batch_pos = pos[start:end].to(next(model.parameters()).device)
            batch_fx = None if fx is None else fx[start:end].to(batch_pos.device)
            bundle = model.forward_features(
                batch_pos[:, :, :3],
                batch_fx,
                retrieval_context=None,
                apply_retrieval_adapter=False,
                return_feature_bundle=True,
            )
            hidden = bundle["pre_head_hidden"]
            pooled = torch.cat(
                [
                    hidden.mean(dim=1),
                    hidden.std(dim=1, unbiased=False),
                    hidden.max(dim=1).values,
                ],
                dim=-1,
            )
            embeddings.append(pooled.cpu())

    if model_was_training:
        model.train()
    return torch.cat(embeddings, dim=0)


@dataclass
class RetrievalIndex:
    embeddings: torch.Tensor
    cond: torch.Tensor
    field_stats: torch.Tensor
    embed_mode: str
    raw_pos: torch.Tensor | None = None
    raw_fx: torch.Tensor | None = None
    raw_cond: torch.Tensor | None = None
    raw_y: torch.Tensor | None = None

    def __post_init__(self):
        self.embeddings = F.normalize(self.embeddings.float(), dim=-1)
        self.cond = self.cond.float()
        self.field_stats = self.field_stats.float()

    def save(self, path: str) -> None:
        payload = {
            "embeddings": self.embeddings.cpu(),
            "cond": self.cond.cpu(),
            "field_stats": self.field_stats.cpu(),
            "embed_mode": self.embed_mode,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, raw_tensors=None):
        payload = torch.load(path, map_location="cpu")
        kwargs = {}
        if raw_tensors is not None:
            kwargs = {
                "raw_pos": raw_tensors[0],
                "raw_fx": raw_tensors[1],
                "raw_cond": raw_tensors[2],
                "raw_y": raw_tensors[3],
            }
        return cls(
            embeddings=payload["embeddings"],
            cond=payload["cond"],
            field_stats=payload["field_stats"],
            embed_mode=payload["embed_mode"],
            **kwargs,
        )

    def retrieve(
        self,
        query_embeddings: torch.Tensor,
        topk: int = 3,
        temperature: float = 1.0,
    ):
        query_embeddings = F.normalize(query_embeddings.float(), dim=-1)
        scores = torch.matmul(query_embeddings.cpu(), self.embeddings.t())
        topk_scores, topk_indices = torch.topk(scores, k=min(topk, self.embeddings.shape[0]), dim=-1)
        weights = torch.softmax(topk_scores / max(temperature, 1e-6), dim=-1)
        return topk_indices, weights, topk_scores

    def get_demo_tensors(self, topk_indices: torch.Tensor):
        if self.raw_pos is None or self.raw_cond is None:
            raise ValueError("Raw tensors are unavailable in this retrieval index.")

        flat_indices = topk_indices.reshape(-1)
        demo_pos = self.raw_pos.index_select(0, flat_indices)
        demo_fx = None if self.raw_fx is None else self.raw_fx.index_select(0, flat_indices)
        demo_cond = self.raw_cond.index_select(0, flat_indices)
        demo_field_stats = self.field_stats.index_select(0, flat_indices)
        demo_y = None if self.raw_y is None else self.raw_y.index_select(0, flat_indices)
        return demo_pos, demo_fx, demo_cond, demo_field_stats, demo_y


def build_retrieval_index(
    pos: torch.Tensor,
    fx: torch.Tensor | None,
    cond: torch.Tensor,
    y: torch.Tensor,
    embed_mode: str = "geom_stat",
    model=None,
    pairwise_bins: int = 0,
) -> RetrievalIndex:
    field_stats = compute_field_stats(y.cpu())

    if embed_mode == "geom_stat":
        embeddings = compute_geom_stat_embedding(pos.cpu(), cond.cpu(), pairwise_bins=pairwise_bins)
    elif embed_mode == "frozen_hidden":
        if model is None:
            raise ValueError("model is required when embed_mode='frozen_hidden'")
        fx_cpu = None if fx is None else fx.cpu()
        embeddings = compute_hidden_embedding(model, pos.cpu(), fx_cpu)
    else:
        raise ValueError(f"Unsupported retrieval embed mode: {embed_mode}")

    return RetrievalIndex(
        embeddings=embeddings,
        cond=cond.cpu(),
        field_stats=field_stats,
        embed_mode=embed_mode,
        raw_pos=pos,
        raw_fx=fx,
        raw_cond=cond,
        raw_y=y,
    )


def load_or_build_retrieval_index(
    path: str,
    pos: torch.Tensor,
    fx: torch.Tensor | None,
    cond: torch.Tensor,
    y: torch.Tensor,
    embed_mode: str = "geom_stat",
    model=None,
    pairwise_bins: int = 0,
) -> RetrievalIndex:
    if path and os.path.exists(path):
        return RetrievalIndex.load(path, raw_tensors=(pos, fx, cond, y))

    index = build_retrieval_index(
        pos=pos,
        fx=fx,
        cond=cond,
        y=y,
        embed_mode=embed_mode,
        model=model,
        pairwise_bins=pairwise_bins,
    )
    if path:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        index.save(path)
    return index
