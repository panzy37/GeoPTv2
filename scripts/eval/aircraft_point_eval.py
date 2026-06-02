#!/usr/bin/env python
import argparse
import csv
import os
import sys

import numpy as np
import torch

from aircraft_case_eval import _load_checkpoint_compat, _set_eval_modules


def _top_indices(values: np.ndarray, k: int) -> np.ndarray:
    if values.size == 0:
        return np.array([], dtype=np.int64)
    k = min(int(k), values.size)
    idx = np.argpartition(-values, kth=k - 1)[:k]
    return idx[np.argsort(-values[idx])]


def main():
    parser = argparse.ArgumentParser(
        description="Save per-point AirCraft test errors for one GeoPT checkpoint.",
        add_help=True,
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--full_mesh", action="store_true")
    parser.add_argument("--case_offset", type=int, default=None)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--save_outputs", action="store_true")
    known, run_args = parser.parse_known_args()

    project_root = os.getcwd()
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    sys.argv = ["run.py"] + run_args
    import run
    from exp.GeoPT_finetune import Exp_Steady

    args = run.args
    run.set_random_seed(args.seed)
    exp = Exp_Steady(args)
    _load_checkpoint_compat(exp)
    exp._ensure_retrieval_index()
    _set_eval_modules(exp)

    loader = exp.test_loader_full if known.full_mesh else exp.test_loader
    case_offset = known.case_offset
    if case_offset is None:
        case_offset = int(getattr(args, "ntrain", 0))

    os.makedirs(known.output_dir, exist_ok=True)
    top_dir = os.path.join(known.output_dir, "top_bad_points")
    os.makedirs(top_dir, exist_ok=True)
    summary_rows = []

    with torch.no_grad():
        for local_case_id, (pos, fx, cond, y) in enumerate(loader):
            pos = pos.cuda()
            fx = fx.cuda()
            cond = cond.cuda()
            y = y.cuda()
            out, y, _ = exp._forward_batch(
                pos,
                fx,
                cond,
                y=y,
                apply_hodge=exp._should_apply_hodge("eval"),
                return_stats=True,
            )

            bsz = out.shape[0]
            for b in range(bsz):
                gid = case_offset + local_case_id * bsz + b
                pos_np = pos[b].detach().cpu().numpy().astype(np.float32)
                y_np = y[b].detach().cpu().numpy().astype(np.float32)
                out_np = out[b].detach().cpu().numpy().astype(np.float32)
                diff_np = out_np - y_np
                point_l2 = np.linalg.norm(diff_np, axis=1)
                target_l2 = np.maximum(np.linalg.norm(y_np, axis=1), 1e-8)
                point_rel = (point_l2 / target_l2).astype(np.float32)
                point_mse = np.mean(diff_np**2, axis=1).astype(np.float32)
                point_mae = np.mean(np.abs(diff_np), axis=1).astype(np.float32)
                channel_abs = np.abs(diff_np).astype(np.float32)

                payload = {
                    "pos": pos_np,
                    "cond": cond[b].detach().cpu().numpy().astype(np.float32),
                    "point_rel_l2": point_rel,
                    "point_mse": point_mse,
                    "point_mae": point_mae,
                    "channel_abs_err": channel_abs,
                }
                if known.save_outputs:
                    payload["y"] = y_np
                    payload["out"] = out_np
                np.savez_compressed(os.path.join(known.output_dir, f"case_{gid:03d}.npz"), **payload)

                top_idx = _top_indices(point_rel, known.topk)
                with open(os.path.join(top_dir, f"case_{gid:03d}_top_bad.csv"), "w", newline="") as handle:
                    fieldnames = [
                        "label",
                        "global_case_id",
                        "point_id",
                        "point_rel_l2",
                        "point_mse",
                        "point_mae",
                        "x",
                        "y",
                        "z",
                        "s",
                        "nx",
                        "ny",
                        "nz",
                    ] + [f"ch{i}_abs_err" for i in range(channel_abs.shape[1])]
                    writer = csv.DictWriter(handle, fieldnames=fieldnames)
                    writer.writeheader()
                    for idx in top_idx:
                        row = {
                            "label": known.label,
                            "global_case_id": gid,
                            "point_id": int(idx),
                            "point_rel_l2": float(point_rel[idx]),
                            "point_mse": float(point_mse[idx]),
                            "point_mae": float(point_mae[idx]),
                        }
                        for name, value in zip(["x", "y", "z", "s", "nx", "ny", "nz"], pos_np[idx, :7]):
                            row[name] = float(value)
                        for ch in range(channel_abs.shape[1]):
                            row[f"ch{ch}_abs_err"] = float(channel_abs[idx, ch])
                        writer.writerow(row)

                summary_rows.append(
                    {
                        "label": known.label,
                        "global_case_id": gid,
                        "n_points": int(point_rel.shape[0]),
                        "mean_point_rel_l2": float(point_rel.mean()),
                        "median_point_rel_l2": float(np.median(point_rel)),
                        "p90_point_rel_l2": float(np.quantile(point_rel, 0.90)),
                        "p95_point_rel_l2": float(np.quantile(point_rel, 0.95)),
                        "p99_point_rel_l2": float(np.quantile(point_rel, 0.99)),
                        "max_point_rel_l2": float(point_rel.max()),
                    }
                )
                print(
                    f"{known.label} case={gid} "
                    f"mean_point_rel={point_rel.mean():.6f} "
                    f"p95={np.quantile(point_rel, 0.95):.6f} "
                    f"max={point_rel.max():.6f}",
                    flush=True,
                )

    summary_path = os.path.join(known.output_dir, "point_summary.csv")
    with open(summary_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[Saved] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
