from __future__ import annotations

import argparse
import os
import sys

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
sys.path = [path for path in sys.path if os.path.abspath(path or os.getcwd()) != THIS_DIR]
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from exp.GeoPT_finetune import Exp_Steady
from ttc.utils import (
    GeoPTTTLCCodec,
    add_shared_geopt_args,
    ensure_supported_ttc_task,
    load_experiment_checkpoint,
    move_batch_to_device,
    set_random_seed,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Extract TTLC basis from GeoPT case latents")
    add_shared_geopt_args(parser)
    parser.add_argument("--ckpt", type=str, required=True, help="path to a trained GeoPT checkpoint")
    parser.add_argument("--rank", type=int, default=16, help="low-rank basis size")
    parser.add_argument("--save_path", type=str, required=True, help="where to save the extracted basis")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_random_seed(args.seed)
    ensure_supported_ttc_task(args)

    exp = Exp_Steady(args)
    load_experiment_checkpoint(exp, args.ckpt)
    codec = GeoPTTTLCCodec(exp)

    latents = []
    with torch.no_grad():
        for batch in exp.train_loader:
            batch = move_batch_to_device(batch, "cuda")
            latent = codec.encode_case(batch)
            latents.append(latent.detach().cpu())

    if not latents:
        raise ValueError("No training latents were collected; check the training split configuration.")

    latents = torch.cat(latents, dim=0)
    mean = latents.mean(dim=0)
    centered = latents - mean
    _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    rank = min(int(args.rank), vh.shape[0])
    basis = vh[:rank].transpose(0, 1).contiguous()

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save(
        {
            "mean": mean,
            "basis": basis,
            "rank": rank,
            "task": ensure_supported_ttc_task(args),
            "source": codec.latent_source,
            "ttlc_mode": codec.ttlc_mode,
            "ttlc_anchor_count": getattr(args, "ttlc_anchor_count", None),
            "ttlc_interp_k": getattr(args, "ttlc_interp_k", None),
            "latent_dim": latents.shape[-1],
            "num_cases": latents.shape[0],
            "explained_singular_values": singular_values[:rank],
        },
        args.save_path,
    )
    print(f"[TTLC] saved basis to {args.save_path}")
    print(
        f"[TTLC] task={ensure_supported_ttc_task(args)} "
        f"ttlc_mode={codec.ttlc_mode} latent_dim={latents.shape[-1]} rank={rank}"
    )


if __name__ == "__main__":
    main()
