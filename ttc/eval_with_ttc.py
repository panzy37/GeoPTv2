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
from ttc.lowrank_correction import TestTimeLowRankCorrection
from ttc.utils import (
    add_shared_geopt_args,
    ensure_supported_ttc_task,
    load_experiment_checkpoint,
    move_batch_to_device,
    set_random_seed,
    unpack_batch,
)
from utils.loss import L2Loss


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Evaluate GeoPT with optional test-time low-rank correction")
    add_shared_geopt_args(parser)
    parser.add_argument("--ckpt", type=str, required=True, help="path to a trained GeoPT checkpoint")
    parser.add_argument("--basis_path", type=str, required=True, help="path to a saved TTLC basis")
    parser.add_argument("--ttc_steps", type=int, default=15, help="number of TTLC optimization steps")
    parser.add_argument("--ttc_lr", type=float, default=0.05, help="TTLC learning rate")
    parser.add_argument("--lambda_cons", type=float, default=1.0, help="consistency loss weight")
    parser.add_argument("--lambda_smooth", type=float, default=0.1, help="smoothness loss weight")
    parser.add_argument("--lambda_prox", type=float, default=1e-3, help="alpha proximity weight")
    parser.add_argument(
        "--ttc_view_ratio",
        type=float,
        default=0.5,
        help="subsample ratio for the second test-time view",
    )
    parser.add_argument(
        "--ttc_view_points",
        type=int,
        default=4096,
        help="cap on the number of points kept in the subsampled view",
    )
    parser.add_argument("--ttc_smooth_k", type=int, default=8, help="kNN size in smoothness loss")
    parser.add_argument(
        "--ttc_smooth_subsample",
        type=int,
        default=1024,
        help="max number of points used for the smoothness graph",
    )
    parser.add_argument(
        "--full_mesh",
        type=int,
        default=0,
        help="evaluate the full-mesh test loader instead of the default test loader",
    )
    return parser


def evaluate_loader(exp, loader, ttc_refiner):
    myloss = L2Loss(size_average=False)
    rel_before = 0.0
    rel_after = 0.0
    mse_before = 0.0
    mse_after = 0.0
    mae_before = 0.0
    mae_after = 0.0
    codec_gap = 0.0

    for batch in loader:
        batch = move_batch_to_device(batch, "cuda")
        pos, fx, cond, y = unpack_batch(batch)
        pred_before_exact, y = exp._forward_batch(
            pos,
            fx,
            cond,
            y=y,
            apply_hodge=exp._should_apply_hodge("eval"),
        )
        result = ttc_refiner.refine(batch)
        pred_before = pred_before_exact
        pred_after = result["pred_after"]
        codec_gap += torch.max(torch.abs(result["pred_before"] - pred_before_exact)).item()
        rel_before += myloss(pred_before, y).item()
        rel_after += myloss(pred_after, y).item()
        mse_before += (pred_before - y).pow(2).mean(dim=1).mean(dim=1).sum().item()
        mse_after += (pred_after - y).pow(2).mean(dim=1).mean(dim=1).sum().item()
        mae_before += torch.abs(pred_before - y).mean(dim=1).mean(dim=1).sum().item()
        mae_after += torch.abs(pred_after - y).mean(dim=1).mean(dim=1).sum().item()

    denom = len(loader.dataset)
    print(f"baseline rel_err:{rel_before / denom}")
    print(f"ttlc rel_err:{rel_after / denom}")
    print(f"baseline mse:{mse_before / denom}")
    print(f"ttlc mse:{mse_after / denom}")
    print(f"baseline mae:{mae_before / denom}")
    print(f"ttlc mae:{mae_after / denom}")
    print(f"ttlc codec baseline max_abs_gap:{codec_gap / denom}")


def main():
    parser = build_parser()
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_random_seed(args.seed)
    ensure_supported_ttc_task(args)

    exp = Exp_Steady(args)
    load_experiment_checkpoint(exp, args.ckpt)
    ttc_refiner = TestTimeLowRankCorrection(
        exp=exp,
        basis_path=args.basis_path,
        steps=args.ttc_steps,
        lr=args.ttc_lr,
        lambda_cons=args.lambda_cons,
        lambda_smooth=args.lambda_smooth,
        lambda_prox=args.lambda_prox,
        view_subsample_ratio=args.ttc_view_ratio,
        view_subsample_points=args.ttc_view_points,
        smooth_k=args.ttc_smooth_k,
        smooth_subsample=args.ttc_smooth_subsample,
    )
    loader = exp.test_loader_full if args.full_mesh else exp.test_loader
    print(f"[TTLC] ckpt={args.ckpt}")
    print(f"[TTLC] basis={args.basis_path}")
    print(f"[TTLC] mode={args.ttlc_mode}")
    print(f"[TTLC] loader={'test_loader_full' if args.full_mesh else 'test_loader'}")
    print("[TTLC] original repo evaluation:")
    exp.model.eval()
    exp._evaluate_loader(loader)
    print("[TTLC] ttc evaluation:")
    evaluate_loader(exp, loader, ttc_refiner)


if __name__ == "__main__":
    main()
