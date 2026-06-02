from __future__ import annotations

import torch

from utils.retrieval_index import compute_geom_stat_embedding, compute_hidden_embedding


def build_query_embedding(args, pos, fx, cond, retrieval_index, model=None):
    if retrieval_index.embed_mode == "geom_stat":
        return compute_geom_stat_embedding(pos.cpu(), cond.cpu(), pairwise_bins=args.retrieval_pairwise_bins)
    if retrieval_index.embed_mode == "frozen_hidden":
        if model is None:
            raise ValueError("model is required when retrieval_embed='frozen_hidden'")
        fx_cpu = None if fx is None else fx.cpu()
        return compute_hidden_embedding(model, pos.cpu(), fx_cpu, batch_size=args.retrieval_hidden_batch_size)
    raise ValueError(f"Unsupported retrieval embed mode: {retrieval_index.embed_mode}")


def compute_retrieval_neighbors(args, pos, fx, cond, retrieval_index, model=None):
    query_embedding = build_query_embedding(args, pos, fx, cond, retrieval_index, model=model)
    topk_indices, weights, scores = retrieval_index.retrieve(
        query_embedding,
        topk=args.retrieval_topk,
        temperature=args.retrieval_temperature,
    )
    return {
        "topk_indices": topk_indices,
        "weights": weights,
        "scores": scores,
    }


def apply_retrieval_prior(args, x, cond, prompt_builder, retrieval_index, topk_indices, weights):
    cond_bank = retrieval_index.cond.index_select(0, topk_indices.reshape(-1))
    cond_bank = cond_bank.reshape(topk_indices.shape[0], topk_indices.shape[1], -1).to(x.device)
    query_cond = cond.reshape(cond.shape[0], -1)

    if args.retrieval_fuse == "cond_bias":
        prior_cond = torch.sum(weights.to(x.device).unsqueeze(-1) * cond_bank, dim=1)
        blended = query_cond + args.retrieval_alpha * (prior_cond - query_cond)
        return blended.reshape_as(cond), None

    if args.retrieval_fuse == "v_bias":
        base_v = prompt_builder(x, cond)
        weighted_v = torch.zeros_like(base_v)
        for retrieval_rank in range(cond_bank.shape[1]):
            demo_cond = cond_bank[:, retrieval_rank, :].reshape_as(cond)
            demo_v = prompt_builder(x, demo_cond)
            weighted_v = weighted_v + weights[:, retrieval_rank].to(x.device).view(-1, 1, 1) * demo_v
        blended_v = base_v + args.retrieval_alpha * (weighted_v - base_v)
        return cond, blended_v

    raise ValueError(f"Unsupported retrieval fuse mode: {args.retrieval_fuse}")
