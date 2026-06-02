#!/usr/bin/env python
import argparse
import csv
import os
from pathlib import Path

import numpy as np


def _top_indices(values: np.ndarray, k: int, largest: bool = True) -> np.ndarray:
    if values.size == 0:
        return np.array([], dtype=np.int64)
    k = min(int(k), values.size)
    score = values if largest else -values
    idx = np.argpartition(-score, kth=k - 1)[:k]
    return idx[np.argsort(-score[idx])]


def _case_id_from_path(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def _row_for_point(category, gid, idx, pos, orig_rel, spec_rel, improvement, orig_mae, spec_mae, mae_improvement, orig_ch, spec_ch):
    row = {
        "category": category,
        "global_case_id": gid,
        "point_id": int(idx),
        "orig_point_rel_l2": float(orig_rel[idx]),
        "spec_point_rel_l2": float(spec_rel[idx]),
        "improvement_orig_minus_spec": float(improvement[idx]),
        "orig_point_mae": float(orig_mae[idx]),
        "spec_point_mae": float(spec_mae[idx]),
        "mae_improvement_orig_minus_spec": float(mae_improvement[idx]),
        "x": float(pos[idx, 0]),
        "y": float(pos[idx, 1]),
        "z": float(pos[idx, 2]),
        "s": float(pos[idx, 3]) if pos.shape[1] > 3 else 0.0,
        "nx": float(pos[idx, 4]) if pos.shape[1] > 4 else 0.0,
        "ny": float(pos[idx, 5]) if pos.shape[1] > 5 else 0.0,
        "nz": float(pos[idx, 6]) if pos.shape[1] > 6 else 0.0,
    }
    for ch in range(orig_ch.shape[1]):
        row[f"orig_ch{ch}_abs_err"] = float(orig_ch[idx, ch])
        row[f"spec_ch{ch}_abs_err"] = float(spec_ch[idx, ch])
        row[f"ch{ch}_abs_improvement"] = float(orig_ch[idx, ch] - spec_ch[idx, ch])
    return row


def main():
    parser = argparse.ArgumentParser(description="Compare per-point AirCraft errors between two methods.")
    parser.add_argument("--orig_dir", required=True)
    parser.add_argument("--spec_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--topk", type=int, default=100)
    args = parser.parse_args()

    orig_dir = Path(args.orig_dir)
    spec_dir = Path(args.spec_dir)
    output_dir = Path(args.output_dir)
    ranked_dir = output_dir / "case_ranked_points"
    output_dir.mkdir(parents=True, exist_ok=True)
    ranked_dir.mkdir(parents=True, exist_ok=True)

    orig_cases = {_case_id_from_path(p): p for p in orig_dir.glob("case_*.npz")}
    spec_cases = {_case_id_from_path(p): p for p in spec_dir.glob("case_*.npz")}
    common = sorted(set(orig_cases) & set(spec_cases))
    summary_rows = []
    region_rows = []

    for gid in common:
        orig = np.load(orig_cases[gid])
        spec = np.load(spec_cases[gid])
        pos = spec["pos"]
        orig_rel = orig["point_rel_l2"]
        spec_rel = spec["point_rel_l2"]
        orig_mae = orig["point_mae"]
        spec_mae = spec["point_mae"]
        orig_ch = orig["channel_abs_err"]
        spec_ch = spec["channel_abs_err"]
        improvement = orig_rel - spec_rel
        mae_improvement = orig_mae - spec_mae
        improved = improvement > 0
        mae_improved = mae_improvement > 0

        ranked_indices = []
        for category, values, largest in [
            ("spec_bad", spec_rel, True),
            ("spec_bad_mae", spec_mae, True),
            ("best_improved", improvement, True),
            ("best_improved_mae", mae_improvement, True),
            ("least_improved_or_worse", improvement, False),
            ("least_improved_or_worse_mae", mae_improvement, False),
        ]:
            for idx in _top_indices(values, args.topk, largest=largest):
                ranked_indices.append(
                    _row_for_point(
                        category,
                        gid,
                        idx,
                        pos,
                        orig_rel,
                        spec_rel,
                        improvement,
                        orig_mae,
                        spec_mae,
                        mae_improvement,
                        orig_ch,
                        spec_ch,
                    )
                )
        ranked_path = ranked_dir / f"case_{gid:03d}_ranked_points.csv"
        with open(ranked_path, "w", newline="") as handle:
            fieldnames = list(ranked_indices[0].keys())
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(ranked_indices)

        x = pos[:, 0]
        y_coord = pos[:, 1] if pos.shape[1] > 1 else np.zeros_like(x)
        z = pos[:, 2]
        sdf = pos[:, 3] if pos.shape[1] > 3 else np.zeros_like(x)
        normal_x = pos[:, 4] if pos.shape[1] > 4 else np.zeros_like(x)
        x_norm = (x - x.min()) / max(float(x.max() - x.min()), 1e-8)
        z_abs = np.abs(z)
        abs_sdf = np.abs(sdf)
        abs_y = np.abs(y_coord)
        bins = {
            "front_x_0_20": x_norm <= 0.2,
            "mid_x_40_60": (x_norm >= 0.4) & (x_norm <= 0.6),
            "rear_x_80_100": x_norm >= 0.8,
            "high_abs_z_top20": z_abs >= np.quantile(z_abs, 0.8),
            "normal_x_positive": normal_x > 0,
            "normal_x_negative": normal_x < 0,
            "surface_abs_sdf_le_1e-6": abs_sdf <= 1e-6,
            "volume_abs_sdf_gt_1e-6": abs_sdf > 1e-6,
            "near_surface_sdf_low20": abs_sdf <= np.quantile(abs_sdf, 0.2),
            "far_surface_sdf_top20": abs_sdf >= np.quantile(abs_sdf, 0.8),
            "near_waterline_y_low20": abs_y <= np.quantile(abs_y, 0.2),
            "below_or_equal_waterline_y": y_coord <= 0,
            "above_waterline_y": y_coord > 0,
        }
        for name, mask in bins.items():
            if not np.any(mask):
                continue
            region_rows.append(
                {
                    "global_case_id": gid,
                    "region": name,
                    "n_points": int(mask.sum()),
                    "orig_mean_point_rel_l2": float(orig_rel[mask].mean()),
                    "spec_mean_point_rel_l2": float(spec_rel[mask].mean()),
                    "mean_improvement": float(improvement[mask].mean()),
                    "improved_ratio": float(improved[mask].mean()),
                    "orig_mean_point_mae": float(orig_mae[mask].mean()),
                    "spec_mean_point_mae": float(spec_mae[mask].mean()),
                    "mean_mae_improvement": float(mae_improvement[mask].mean()),
                    "mae_improved_ratio": float(mae_improved[mask].mean()),
                }
            )

        worst_idx = int(np.argmax(spec_rel))
        best_idx = int(np.argmax(improvement))
        least_idx = int(np.argmin(improvement))
        worst_mae_idx = int(np.argmax(spec_mae))
        best_mae_idx = int(np.argmax(mae_improvement))
        least_mae_idx = int(np.argmin(mae_improvement))
        summary_rows.append(
            {
                "global_case_id": gid,
                "n_points": int(spec_rel.shape[0]),
                "orig_mean_point_rel_l2": float(orig_rel.mean()),
                "spec_mean_point_rel_l2": float(spec_rel.mean()),
                "mean_point_improvement": float(improvement.mean()),
                "improved_ratio": float(improved.mean()),
                "worsened_ratio": float((improvement < 0).mean()),
                "orig_mean_point_mae": float(orig_mae.mean()),
                "spec_mean_point_mae": float(spec_mae.mean()),
                "mean_point_mae_improvement": float(mae_improvement.mean()),
                "mae_improved_ratio": float(mae_improved.mean()),
                "mae_worsened_ratio": float((mae_improvement < 0).mean()),
                "spec_p95_point_rel_l2": float(np.quantile(spec_rel, 0.95)),
                "spec_p99_point_rel_l2": float(np.quantile(spec_rel, 0.99)),
                "spec_p95_point_mae": float(np.quantile(spec_mae, 0.95)),
                "spec_p99_point_mae": float(np.quantile(spec_mae, 0.99)),
                "worst_point_id": worst_idx,
                "worst_point_spec_rel_l2": float(spec_rel[worst_idx]),
                "worst_point_orig_rel_l2": float(orig_rel[worst_idx]),
                "worst_point_improvement": float(improvement[worst_idx]),
                "worst_mae_point_id": worst_mae_idx,
                "worst_mae_point_spec_mae": float(spec_mae[worst_mae_idx]),
                "worst_mae_point_orig_mae": float(orig_mae[worst_mae_idx]),
                "worst_mae_point_improvement": float(mae_improvement[worst_mae_idx]),
                "best_improved_point_id": best_idx,
                "best_point_orig_rel_l2": float(orig_rel[best_idx]),
                "best_point_spec_rel_l2": float(spec_rel[best_idx]),
                "best_point_improvement": float(improvement[best_idx]),
                "best_mae_improved_point_id": best_mae_idx,
                "best_mae_point_orig_mae": float(orig_mae[best_mae_idx]),
                "best_mae_point_spec_mae": float(spec_mae[best_mae_idx]),
                "best_mae_point_improvement": float(mae_improvement[best_mae_idx]),
                "least_improved_point_id": least_idx,
                "least_point_orig_rel_l2": float(orig_rel[least_idx]),
                "least_point_spec_rel_l2": float(spec_rel[least_idx]),
                "least_point_improvement": float(improvement[least_idx]),
                "least_mae_improved_point_id": least_mae_idx,
                "least_mae_point_orig_mae": float(orig_mae[least_mae_idx]),
                "least_mae_point_spec_mae": float(spec_mae[least_mae_idx]),
                "least_mae_point_improvement": float(mae_improvement[least_mae_idx]),
            }
        )
        print(
            f"case={gid} improved_ratio={improved.mean():.4f} "
            f"spec_mean={spec_rel.mean():.6f} worst={spec_rel[worst_idx]:.6f}",
            flush=True,
        )

    with open(output_dir / "point_case_summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    with open(output_dir / "point_region_summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(region_rows[0].keys()))
        writer.writeheader()
        writer.writerows(region_rows)
    print(f"[Saved] {output_dir}", flush=True)


if __name__ == "__main__":
    main()
