#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import gc
import importlib
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from aircraft_case_eval import _load_checkpoint_compat, _set_eval_modules


DATASETS = {
    "nasa": {
        "display": "NASA",
        "case_dir": "nasa_case_eval",
        "point_dir": "nasa_point_eval",
        "comparison_csv": "nasa_geopt_vs_patchspectral_sampled_comparison.csv",
        "comparison_json": "nasa_geopt_vs_patchspectral_sampled_summary.json",
        "baseline_csv": "geopt_original_sampled.csv",
        "spectral_csv": "patch_spectral_sampled.csv",
        "baseline_point_dir": "geopt_original_sampled",
        "spectral_point_dir": "patch_spectral_sampled",
        "baseline_checkpoint": "nasa_geopt_transolver_new_data",
        "spectral_checkpoint": "nasa_geopt_8layers_patchspectral_adapterbasic_outputres_lambda2e4_lr3p5e4",
        "channel_names": ["p"],
        "good_count": 4,
        "hard_count": 3,
    },
    "dtchull": {
        "display": "DTCHull",
        "case_dir": "dtchull_case_eval",
        "point_dir": "dtchull_point_eval",
        "comparison_csv": "dtchull_geopt_vs_patchspectral_sampled_comparison.csv",
        "comparison_json": "dtchull_geopt_vs_patchspectral_sampled_summary.json",
        "baseline_csv": "geopt_original_sampled.csv",
        "spectral_csv": "patch_spectral_sampled.csv",
        "baseline_point_dir": "geopt_original_sampled",
        "spectral_point_dir": "patch_spectral_sampled",
        "baseline_checkpoint": "hull_geopt_transolver_new_data_correct",
        "spectral_checkpoint": "hull_geopt_8layers_patchspectral",
        "channel_names": ["u", "v", "p", "alpha"],
        "good_count": 4,
        "hard_count": 3,
    },
    "dtchull_paper": {
        "display": "DTCHull",
        "output_name": "dtchull",
        "case_dir": "dtchull_paper_case_eval",
        "point_dir": "dtchull_paper_point_eval",
        "comparison_csv": "dtchull_geopt_vs_patchspectral_sampled_comparison.csv",
        "comparison_json": "dtchull_geopt_vs_patchspectral_sampled_summary.json",
        "baseline_csv": "geopt_paper_baseline_sampled.csv",
        "spectral_csv": "patch_spectral_sampled.csv",
        "baseline_point_dir": "geopt_paper_baseline_sampled",
        "spectral_point_dir": "../dtchull_point_eval/patch_spectral_sampled",
        "baseline_checkpoint": "dtchull_transolver_8layers_geopt_cond",
        "spectral_checkpoint": "hull_geopt_8layers_patchspectral",
        "channel_names": ["u", "v", "p", "alpha"],
        "good_count": 4,
        "hard_count": 3,
    },
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{}]
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _as_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value in {"", None}:
        return default
    return float(value)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    av = a[mask] - a[mask].mean()
    bv = b[mask] - b[mask].mean()
    denom = np.sqrt((av * av).sum() * (bv * bv).sum())
    if denom <= 1e-12:
        return float("nan")
    return float((av * bv).sum() / denom)


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    return _safe_corr(_rankdata(a[mask]), _rankdata(b[mask]))


def _numeric_columns(rows: list[dict[str, str]], prefix: str, suffix: str) -> list[int]:
    found = set()
    for row in rows:
        for key in row:
            if key.startswith(prefix) and key.endswith(suffix):
                mid = key[len(prefix) : len(key) - len(suffix)]
                if mid.isdigit():
                    found.add(int(mid))
    return sorted(found)


def _cond_label(row: dict[str, str]) -> str:
    cond_keys = sorted(
        [key for key in row if key.startswith("cond_")],
        key=lambda key: int(key.split("_")[-1]) if key.split("_")[-1].isdigit() else 999,
    )
    if not cond_keys:
        return "condition"
    parts = [f"c{i}={_as_float(row, key):g}" for i, key in enumerate(cond_keys)]
    return "/".join(parts)


def _scatter_xz(
    path: Path,
    pos: np.ndarray,
    values: np.ndarray,
    title: str,
    cmap: str = "viridis",
    center_zero: bool = False,
    max_points: int = 12000,
) -> None:
    rng = np.random.default_rng(7)
    pos = np.asarray(pos)
    values = np.asarray(values)
    if pos.shape[0] > max_points:
        idx = np.sort(rng.choice(pos.shape[0], size=max_points, replace=False))
        pos = pos[idx]
        values = values[idx]
    finite = np.isfinite(values)
    if finite.sum() == 0:
        values = np.zeros_like(values)
        finite = np.ones_like(values, dtype=bool)
    kwargs = {}
    if center_zero:
        vmax = float(np.nanquantile(np.abs(values[finite]), 0.98))
        vmax = max(vmax, 1e-8)
        kwargs.update(vmin=-vmax, vmax=vmax)
    else:
        vmin = float(np.nanquantile(values[finite], 0.02))
        vmax = float(np.nanquantile(values[finite], 0.98))
        if vmax <= vmin:
            vmax = vmin + 1e-8
        kwargs.update(vmin=vmin, vmax=vmax)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.2, 5.2))
    sc = plt.scatter(pos[:, 0], pos[:, 2], c=values, s=2, cmap=cmap, linewidths=0, **kwargs)
    plt.colorbar(sc, shrink=0.84)
    plt.xlabel("x")
    plt.ylabel("z")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _scatter_points_overlay(path: Path, pos: np.ndarray, best_idx: np.ndarray, worst_idx: np.ndarray, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    bg_idx = np.arange(pos.shape[0])
    if bg_idx.size > 15000:
        bg_idx = np.sort(rng.choice(bg_idx, size=15000, replace=False))
    plt.figure(figsize=(7.2, 5.2))
    plt.scatter(pos[bg_idx, 0], pos[bg_idx, 2], s=1, c="#d0d0d0", linewidths=0, label="sampled mesh")
    plt.scatter(pos[best_idx, 0], pos[best_idx, 2], s=12, c="#2ca02c", linewidths=0, label="top improved")
    plt.scatter(pos[worst_idx, 0], pos[worst_idx, 2], s=12, c="#d62728", linewidths=0, label="top worsened")
    plt.xlabel("x")
    plt.ylabel("z")
    plt.title(title)
    plt.legend(markerscale=2)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _topk(values: np.ndarray, k: int, largest: bool = True) -> np.ndarray:
    k = min(k, values.shape[0])
    if k <= 0:
        return np.array([], dtype=np.int64)
    score = values if largest else -values
    idx = np.argpartition(-score, kth=k - 1)[:k]
    return idx[np.argsort(-score[idx])]


def _case_list_from_summary(summary: dict, key: str, count: int) -> list[int]:
    values = summary.get(key, [])
    out = []
    for item in values:
        if isinstance(item, dict):
            if "global_case_id" in item:
                out.append(int(item["global_case_id"]))
            elif "case" in item:
                out.append(int(item["case"]))
        else:
            out.append(int(item))
        if len(out) >= count:
            break
    return out


def _select_cases(root: Path, cfg: dict, explicit: str | None) -> tuple[list[int], set[int], set[int]]:
    summary_path = root / "analysis" / cfg["case_dir"] / cfg["comparison_json"]
    summary = json.loads(summary_path.read_text())
    best = _case_list_from_summary(summary, "best_improvements_top10", int(cfg["good_count"]))
    worst = _case_list_from_summary(summary, "worst_improvements_top10", int(cfg["hard_count"]))
    if explicit:
        selected = [int(part.strip()) for part in explicit.split(",") if part.strip()]
    else:
        selected = []
        for gid in best + worst:
            if gid not in selected:
                selected.append(gid)
    return selected, set(best), set(worst)


def _plot_global_effectiveness(dataset: str, root: Path, out_dir: Path) -> dict:
    cfg = DATASETS[dataset]
    case_dir = root / "analysis" / cfg["case_dir"]
    point_dir = root / "analysis" / cfg["point_dir"] / "comparison"
    orig_rows = _read_csv(case_dir / cfg["baseline_csv"])
    spec_rows = _read_csv(case_dir / cfg["spectral_csv"])
    comp_rows = _read_csv(case_dir / cfg["comparison_csv"])
    orig_by_case = {int(row["global_case_id"]): row for row in orig_rows}
    spec_by_case = {int(row["global_case_id"]): row for row in spec_rows}
    cases = sorted(set(orig_by_case) & set(spec_by_case))
    orig_rel = np.array([_as_float(orig_by_case[c], "rel_l2") for c in cases], dtype=np.float64)
    spec_rel = np.array([_as_float(spec_by_case[c], "rel_l2") for c in cases], dtype=np.float64)
    improvement = orig_rel - spec_rel
    rel_improvement = improvement / np.maximum(orig_rel, 1e-12)

    out_global = out_dir / "global_effectiveness"
    out_global.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(5.8, 5.5))
    sc = plt.scatter(orig_rel, spec_rel, s=34, c=rel_improvement, cmap="viridis")
    lo = min(float(orig_rel.min()), float(spec_rel.min()))
    hi = max(float(orig_rel.max()), float(spec_rel.max()))
    plt.plot([lo, hi], [lo, hi], "--", c="black", linewidth=1)
    plt.xlabel("GeoPT baseline Rel-L2")
    plt.ylabel("PatchSpectral Rel-L2")
    plt.title(f"{cfg['display']} case-level Rel-L2")
    plt.colorbar(sc, label="relative improvement")
    plt.tight_layout()
    plt.savefig(out_global / "case_rel_l2_scatter.png", dpi=180)
    plt.close()

    order = np.argsort(improvement)
    plt.figure(figsize=(9.2, 4.5))
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in improvement[order]]
    plt.bar(np.arange(len(cases)), improvement[order], color=colors)
    tick_step = max(1, len(cases) // 12)
    plt.xticks(np.arange(len(cases))[::tick_step], [str(cases[i]) for i in order[::tick_step]], rotation=45)
    plt.xlabel("case id sorted by absolute improvement")
    plt.ylabel("Rel-L2 improvement")
    plt.title(f"{cfg['display']} improvement per case")
    plt.tight_layout()
    plt.savefig(out_global / "case_improvement_sorted.png", dpi=180)
    plt.close()

    cond_groups: dict[str, list[float]] = {}
    for row in comp_rows:
        label = _cond_label(row)
        cond_groups.setdefault(label, []).append(_as_float(row, "relative_improvement"))
    if cond_groups:
        labels = sorted(cond_groups)
        plt.figure(figsize=(max(8.0, 0.55 * len(labels)), 4.8))
        plt.boxplot([cond_groups[label] for label in labels], labels=labels, showmeans=True)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("relative improvement")
        plt.title(f"Improvement by {cfg['display']} condition")
        plt.tight_layout()
        plt.savefig(out_global / "condition_group_improvement_boxplot.png", dpi=180)
        plt.close()

    channel_rows = []
    channels = _numeric_columns(comp_rows, "orig_ch", "_rel_l2")
    if channels:
        orig_ch = []
        spec_ch = []
        names = cfg["channel_names"]
        for ch in channels:
            o = np.array([_as_float(row, f"orig_ch{ch}_rel_l2") for row in comp_rows], dtype=np.float64)
            s = np.array([_as_float(row, f"spec_ch{ch}_rel_l2") for row in comp_rows], dtype=np.float64)
            orig_ch.append(float(o.mean()))
            spec_ch.append(float(s.mean()))
            label = names[ch] if ch < len(names) else f"ch{ch}"
            channel_rows.append(
                {
                    "channel": label,
                    "baseline_mean_rel_l2": float(o.mean()),
                    "spectral_mean_rel_l2": float(s.mean()),
                    "abs_improvement": float((o - s).mean()),
                    "relative_improvement": float((o - s).mean() / max(o.mean(), 1e-12)),
                }
            )
        x = np.arange(len(channels))
        width = 0.38
        plt.figure(figsize=(max(6.2, 1.0 * len(channels)), 4.6))
        plt.bar(x - width / 2, orig_ch, width, label="GeoPT")
        plt.bar(x + width / 2, spec_ch, width, label="PatchSpectral")
        plt.xticks(x, [row["channel"] for row in channel_rows])
        plt.ylabel("mean channel Rel-L2")
        plt.title("Channel-wise Rel-L2 comparison")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_global / "channel_rel_l2_bars.png", dpi=180)
        plt.close()
        _write_csv(out_global / "channel_summary.csv", channel_rows)

    point_case_summary = point_dir / "point_case_summary.csv"
    if point_case_summary.exists():
        point_rows = _read_csv(point_case_summary)
        improved_ratio = np.array([_as_float(row, "improved_ratio") for row in point_rows], dtype=np.float64)
        plt.figure(figsize=(7.0, 4.4))
        plt.hist(improved_ratio, bins=min(12, max(3, len(improved_ratio) // 2)), color="#4c78a8", edgecolor="white")
        plt.xlabel("point-level improved ratio")
        plt.ylabel("number of cases")
        plt.title("Point-level improvement coverage")
        plt.tight_layout()
        plt.savefig(out_global / "point_improved_ratio_hist.png", dpi=180)
        plt.close()

    summary = {
        "dataset": dataset,
        "num_cases": int(len(cases)),
        "baseline_mean_rel_l2": float(orig_rel.mean()),
        "spectral_mean_rel_l2": float(spec_rel.mean()),
        "mean_abs_improvement": float(improvement.mean()),
        "mean_relative_improvement": float(rel_improvement.mean()),
        "median_relative_improvement": float(np.median(rel_improvement)),
        "improved_cases": int((improvement > 0).sum()),
        "worse_cases": int((improvement < 0).sum()),
    }
    with (out_global / "global_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def _case_studies(dataset: str, root: Path, case_ids: list[int], best_cases: set[int], worst_cases: set[int], out_dir: Path) -> list[dict]:
    cfg = DATASETS[dataset]
    orig_dir = root / "analysis" / cfg["point_dir"] / cfg["baseline_point_dir"]
    spec_dir = root / "analysis" / cfg["point_dir"] / cfg["spectral_point_dir"]
    rows = []
    for gid in case_ids:
        orig_path = orig_dir / f"case_{gid:03d}.npz"
        spec_path = spec_dir / f"case_{gid:03d}.npz"
        if not orig_path.exists() or not spec_path.exists():
            print(f"[Skip] missing point npz for {dataset} case {gid}", flush=True)
            continue
        orig = np.load(orig_path)
        spec = np.load(spec_path)
        pos = spec["pos"]
        orig_mae = orig["point_mae"]
        spec_mae = spec["point_mae"]
        improvement = orig_mae - spec_mae
        orig_rel = orig["point_rel_l2"]
        spec_rel = spec["point_rel_l2"]
        case_kind = "best" if gid in best_cases else "hard" if gid in worst_cases else "selected"
        case_dir = out_dir / "case_studies" / f"{case_kind}_case_{gid:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        _scatter_xz(case_dir / "baseline_point_mae_xz.png", pos, orig_mae, f"{cfg['display']} case {gid}: baseline point MAE")
        _scatter_xz(case_dir / "spectral_point_mae_xz.png", pos, spec_mae, f"{cfg['display']} case {gid}: spectral point MAE")
        _scatter_xz(
            case_dir / "mae_improvement_xz.png",
            pos,
            improvement,
            f"{cfg['display']} case {gid}: MAE improvement",
            cmap="coolwarm",
            center_zero=True,
        )
        best_idx = _topk(improvement, 100, largest=True)
        worst_idx = _topk(improvement, 100, largest=False)
        _scatter_points_overlay(case_dir / "top_improved_worsened_points_xz.png", pos, best_idx, worst_idx, f"{cfg['display']} case {gid}: point ranking")

        if "channel_abs_err" in orig and "channel_abs_err" in spec:
            ch_orig = orig["channel_abs_err"].mean(axis=0)
            ch_spec = spec["channel_abs_err"].mean(axis=0)
            names = cfg["channel_names"]
            labels = [names[i] if i < len(names) else f"ch{i}" for i in range(len(ch_orig))]
            x = np.arange(len(ch_orig))
            width = 0.38
            plt.figure(figsize=(max(6.2, 1.0 * len(ch_orig)), 4.5))
            plt.bar(x - width / 2, ch_orig, width, label="GeoPT")
            plt.bar(x + width / 2, ch_spec, width, label="PatchSpectral")
            plt.xticks(x, labels)
            plt.ylabel("mean absolute error")
            plt.title(f"{cfg['display']} case {gid}: channel MAE")
            plt.legend()
            plt.tight_layout()
            plt.savefig(case_dir / "channel_mae_bars.png", dpi=180)
            plt.close()

        point_rows = []
        for category, indices in [("best_improved", best_idx[:20]), ("worst_worsened", worst_idx[:20])]:
            for idx in indices:
                point_rows.append(
                    {
                        "category": category,
                        "global_case_id": gid,
                        "point_id": int(idx),
                        "x": float(pos[idx, 0]),
                        "y": float(pos[idx, 1]),
                        "z": float(pos[idx, 2]),
                        "baseline_point_mae": float(orig_mae[idx]),
                        "spectral_point_mae": float(spec_mae[idx]),
                        "mae_improvement": float(improvement[idx]),
                    }
                )
        _write_csv(case_dir / "ranked_points_top20.csv", point_rows)
        rows.append(
            {
                "global_case_id": gid,
                "case_kind": case_kind,
                "baseline_mean_point_rel_l2": float(orig_rel.mean()),
                "spectral_mean_point_rel_l2": float(spec_rel.mean()),
                "mean_point_rel_l2_improvement": float((orig_rel - spec_rel).mean()),
                "baseline_mean_point_mae": float(orig_mae.mean()),
                "spectral_mean_point_mae": float(spec_mae.mean()),
                "mean_point_mae_improvement": float(improvement.mean()),
                "mae_improved_ratio": float((improvement > 0).mean()),
                "best_point_mae_improvement": float(improvement[best_idx[0]]),
                "worst_point_mae_improvement": float(improvement[worst_idx[0]]),
            }
        )
    _write_csv(out_dir / "case_studies" / "case_study_summary.csv", rows)
    return rows


def _preset_args(dataset: str, spectral: bool, checkpoint: str, gpu: str) -> list[str]:
    preset_dataset = "dtchull" if dataset == "dtchull_paper" else dataset
    common = [
        "--gpu",
        gpu,
        "--task",
        "GeoPT_finetune",
        "--geotype",
        "unstructured",
        "--space_dim",
        "3",
        "--fun_dim",
        "11",
        "--model",
        "Transolver",
        "--n_hidden",
        "256",
        "--n_heads",
        "8",
        "--n_layers",
        "8",
        "--mlp_ratio",
        "2",
        "--slice_num",
        "32",
        "--batch-size",
        "1",
        "--epochs",
        "200",
        "--eval",
        "1",
        "--save_name",
        checkpoint,
        "--load_name",
        checkpoint,
    ]
    if preset_dataset == "nasa":
        args = [
            "--data_path",
            "./nasa_npys",
            "--loader",
            "NASA",
            "--dynamics",
            "nasa",
            "--out_dim",
            "1",
            "--normalize",
            "1",
            "--ntrain",
            "105",
            "--ntest",
            "44",
        ] + common
        if spectral:
            args += [
                "--seed",
                "42",
                "--prompt_mode",
                "manual",
                "--use_condition_adapter",
                "0",
                "--use_patch_spectral_adapter",
                "1",
                "--patch_spectral_train_mode",
                "joint_finetune",
                "--patch_spectral_output_mode",
                "output_residual",
                "--patch_spectral_feature_mode",
                "adapter_basic",
                "--patch_spectral_transform",
                "dct",
                "--patch_spectral_low_freq_modes",
                "6",
                "--patch_spectral_layers",
                "6",
                "--patch_spectral_k",
                "16",
                "--patch_spectral_q_dim",
                "14",
                "--patch_spectral_hidden",
                "64",
                "--patch_spectral_z_dim",
                "64",
                "--patch_spectral_knn_chunk",
                "512",
                "--patch_spectral_candidate_size",
                "8192",
                "--patch_spectral_nasa_stream_eta",
                "0.5",
                "--lambda_patch_spectral",
                "2e-4",
                "--lr",
                "3.5e-4",
                "--max_grad_norm",
                "1.0",
            ]
        return args
    if preset_dataset == "dtchull":
        args = [
            "--data_path",
            "./dtchull_npys",
            "--loader",
            "DTCHull",
            "--dynamics",
            "hull",
            "--out_dim",
            "4",
            "--normalize",
            "1",
            "--ntrain",
            "100",
            "--ntest",
            "20",
        ] + common
        if spectral:
            args += [
                "--seed",
                "42",
                "--prompt_mode",
                "manual",
                "--use_condition_adapter",
                "0",
                "--use_patch_spectral_adapter",
                "1",
                "--patch_spectral_layers",
                "4,6",
                "--patch_spectral_k",
                "16",
                "--patch_spectral_hidden",
                "64",
                "--patch_spectral_z_dim",
                "64",
                "--patch_spectral_knn_chunk",
                "512",
                "--patch_spectral_candidate_size",
                "4096",
                "--patch_spectral_surface_eps",
                "1e-6",
                "--patch_spectral_waterline",
                "0.0",
                "--patch_spectral_hull_stream_weight",
                "1.0",
                "--patch_spectral_hull_waterline_weight",
                "0.5",
                "--patch_spectral_hull_perp_weight",
                "0.5",
                "--lambda_patch_spectral",
                "1e-4",
                "--lr",
                "5e-4",
                "--max_grad_norm",
                "1.0",
            ]
        return args
    raise ValueError(f"unsupported dataset: {dataset}")


def _build_exp(args_list: list[str]):
    project_root = os.getcwd()
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    sys.argv = ["run.py"] + args_list
    if "run" in sys.modules:
        run = importlib.reload(sys.modules["run"])
    else:
        import run
    from exp.GeoPT_finetune import Exp_Steady

    run.set_random_seed(run.args.seed)
    exp = Exp_Steady(run.args)
    _load_checkpoint_compat(exp)
    exp._ensure_retrieval_index()
    _set_eval_modules(exp)
    return exp


def _energy(x: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    return x.pow(2).mean(dim=dims).sqrt()


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float32)


def _band_slices(k: int) -> dict[str, slice]:
    low_stop = max(1, k // 4)
    high_start = min(k - 1, max(low_stop + 1, (3 * k) // 4))
    return {
        "low": slice(0, low_stop),
        "mid": slice(low_stop, high_start),
        "high": slice(high_start, k),
    }


def _adapt_coeff_debug(adapter, q, cond, transform, norm, freq_adapter, freq_mixer=None, freq_alpha=None):
    coeff = torch.einsum("rk,bnkc->bnrc", transform, q)
    cond_feat = adapter._condition_features(cond, dtype=q.dtype, device=q.device)
    cond_bias = adapter.cond_proj(cond_feat)[:, None, None, :]
    active_modes = coeff.shape[2]
    if 0 < adapter.low_freq_modes < active_modes:
        active_modes = adapter.low_freq_modes
    coeff_active = coeff[:, :, :active_modes, :]
    if freq_mixer is not None and freq_alpha is not None:
        delta = torch.zeros_like(coeff)
        active_bias = cond_bias.expand(-1, coeff_active.shape[1], active_modes, -1)
        delta[:, :, :active_modes, :] = torch.tanh(freq_alpha) * freq_mixer(coeff_active + active_bias)
    else:
        raw_delta = freq_adapter(norm(coeff) + cond_bias)
        if active_modes < coeff.shape[2]:
            delta = torch.zeros_like(raw_delta)
            delta[:, :, :active_modes, :] = raw_delta[:, :, :active_modes, :]
        else:
            delta = raw_delta
    coeff_out = coeff + delta
    q_out = torch.einsum("rm,bnrc->bnmc", transform, coeff_out)
    return coeff, delta, coeff_out, q_out


def _branch_debug(adapter, q, cond, transform, norm, freq_adapter, freq_mixer=None, freq_alpha=None) -> dict:
    coeff, delta, coeff_out, q_out = _adapt_coeff_debug(adapter, q, cond, transform, norm, freq_adapter, freq_mixer, freq_alpha)
    q_delta = q_out - q
    bands = _band_slices(coeff.shape[2])
    maps = {
        "q_energy": _to_numpy(_energy(q, dims=(2, 3))[0]),
        "delta_coeff_energy": _to_numpy(_energy(delta, dims=(2, 3))[0]),
        "q_change_energy": _to_numpy(_energy(q_delta, dims=(2, 3))[0]),
        "q_out_energy": _to_numpy(_energy(q_out, dims=(2, 3))[0]),
    }
    for name, band in bands.items():
        maps[f"coeff_{name}_energy"] = _to_numpy(_energy(coeff[:, :, band, :], dims=(2, 3))[0])
        maps[f"delta_coeff_{name}_energy"] = _to_numpy(_energy(delta[:, :, band, :], dims=(2, 3))[0])
    active_modes = int(getattr(adapter, "low_freq_modes", 0)) or coeff_out.shape[2]
    if getattr(adapter, "use_coeff_stats", False):
        z = adapter._pool_with_coeff_stats(q_out, coeff_out[:, :, :active_modes, :])
    else:
        z = adapter._pool_standard(q_out)
    maps["patch_z_norm"] = _to_numpy(z[0].pow(2).mean(dim=-1).sqrt())
    freq = {
        "coeff": _to_numpy(_energy(coeff, dims=(1, 3))[0]),
        "delta": _to_numpy(_energy(delta, dims=(1, 3))[0]),
        "coeff_out": _to_numpy(_energy(coeff_out, dims=(1, 3))[0]),
    }
    center = q[:, :, 0, :]
    q_mean = q.mean(dim=2)
    q_std = q.std(dim=2, unbiased=False)
    q_absmax = q.abs().amax(dim=2)
    time_features = torch.cat([center, q_mean, q_std, q_absmax], dim=-1)
    freq_parts = []
    for band in bands.values():
        coeff_band = coeff[:, :, band, :]
        delta_band = delta[:, :, band, :]
        freq_parts.extend(
            [
                coeff_band.mean(dim=2),
                coeff_band.abs().mean(dim=2),
                coeff_band.pow(2).mean(dim=2).sqrt(),
                delta_band.abs().mean(dim=2),
                delta_band.pow(2).mean(dim=2).sqrt(),
            ]
        )
    freq_features = torch.cat(freq_parts, dim=-1)
    return {
        "maps": maps,
        "freq": freq,
        "z": z,
        "time_features": time_features,
        "freq_features": freq_features,
    }


def _debug_adapter(adapter, pos, cond, prompt) -> dict:
    build_condition_frame = __import__("utils.condition_frame", fromlist=["build_condition_frame"]).build_condition_frame
    transform_position_features = __import__("utils.condition_frame", fromlist=["transform_position_features"]).transform_position_features
    rotation = build_condition_frame(cond, adapter.dynamics, dtype=pos.dtype, device=pos.device)
    aligned_pos = transform_position_features(pos, rotation)
    with torch.no_grad():
        indices = adapter._chunked_knn(aligned_pos[:, :, :3])
    parts = adapter._patch_components(aligned_pos, indices, prompt=prompt)
    raw_parts = adapter._patch_components(pos, indices, prompt=prompt)
    dct = adapter.dct.to(device=pos.device, dtype=pos.dtype)
    haar = adapter.haar.to(device=pos.device, dtype=pos.dtype)
    out = {"branches": {}, "selected_maps": {}, "time_features": None, "freq_features": None, "z": None, "surface_mask": None}
    if adapter.dynamics == "nasa":
        q = adapter._build_q_nasa(parts, cond, raw_parts=raw_parts)
        branch = _branch_debug(
            adapter,
            q,
            cond,
            dct,
            adapter.dct_norm,
            adapter.dct_adapter,
            getattr(adapter, "dct_freq_mixer", None),
            getattr(adapter, "dct_freq_alpha", None),
        )
        out["branches"]["nasa_dct"] = branch
        out["selected_maps"] = branch["maps"]
        out["time_features"] = branch["time_features"]
        out["freq_features"] = branch["freq_features"]
        out["z"] = branch["z"]
        return out
    if adapter.dynamics == "hull":
        surface = _branch_debug(
            adapter,
            adapter._build_q_hull_surface(parts),
            cond,
            dct,
            adapter.dct_norm,
            adapter.dct_adapter,
            getattr(adapter, "dct_freq_mixer", None),
            getattr(adapter, "dct_freq_alpha", None),
        )
        volume = _branch_debug(
            adapter,
            adapter._build_q_hull_volume(parts),
            cond,
            haar,
            adapter.volume_wave_norm,
            adapter.volume_wave_adapter,
            getattr(adapter, "volume_wave_freq_mixer", None),
            getattr(adapter, "volume_wave_freq_alpha", None),
        )
        mask = parts["surface_mask"][:, :, 0:1]
        mask_np = _to_numpy(mask[0, :, 0])
        selected_maps = {}
        for key in surface["maps"]:
            selected_maps[key] = mask_np * surface["maps"][key] + (1.0 - mask_np) * volume["maps"][key]
        out["branches"]["hull_surface_dct"] = surface
        out["branches"]["hull_volume_haar"] = volume
        out["selected_maps"] = selected_maps
        out["time_features"] = mask * surface["time_features"] + (1.0 - mask) * volume["time_features"]
        out["freq_features"] = mask * surface["freq_features"] + (1.0 - mask) * volume["freq_features"]
        out["z"] = mask * surface["z"] + (1.0 - mask) * volume["z"]
        out["surface_mask"] = mask_np
        return out
    raise ValueError(f"unsupported patch spectral dynamics: {adapter.dynamics}")


def _patch_capture_layers(exp):
    captured = {}
    adapter = getattr(exp, "patch_spectral_adapter", None)
    if adapter is None:
        return captured, lambda: None
    orig_fuse = adapter.fuse
    orig_output = adapter.output_residual

    def fuse(layer_idx, hidden, z, return_gate=False):
        try:
            result = orig_fuse(layer_idx, hidden, z, return_gate=return_gate)
        except TypeError:
            result = orig_fuse(layer_idx, hidden, z)
        if isinstance(result, tuple) and len(result) == 3:
            hidden_out, delta, gate = result
            captured[f"delta_l{layer_idx}"] = delta.detach().cpu()
            if gate is not None:
                captured[f"gate_l{layer_idx}"] = gate.detach().cpu()
            return result
        hidden_out, delta = result
        captured[f"delta_l{layer_idx}"] = delta.detach().cpu()
        if return_gate:
            return hidden_out, delta, None
        return hidden_out, delta

    def output_residual(z, hidden=None, return_gate=False):
        try:
            result = orig_output(z, hidden=hidden, return_gate=return_gate)
        except TypeError:
            result = orig_output(z)
        if isinstance(result, tuple):
            delta = result[0]
            gate = result[1] if len(result) > 1 else None
            captured["output_residual_delta"] = delta.detach().cpu()
            if gate is not None:
                captured["output_residual_gate"] = gate.detach().cpu()
            return result
        captured["output_residual_delta"] = result.detach().cpu()
        if return_gate:
            return result, None
        return result

    adapter.fuse = fuse
    adapter.output_residual = output_residual

    def restore():
        adapter.fuse = orig_fuse
        adapter.output_residual = orig_output

    return captured, restore


def _plot_freq_curve(path: Path, freq: dict[str, np.ndarray], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.5, 4.2))
    for name, values in freq.items():
        plt.plot(np.arange(values.shape[0]), values, marker="o", linewidth=1.5, label=name)
    plt.xlabel("frequency index")
    plt.ylabel("RMS over points/channels")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _x_region(pos: np.ndarray) -> np.ndarray:
    x = pos[:, 0]
    x_norm = (x - x.min()) / max(float(np.ptp(x)), 1e-8)
    region = np.zeros_like(x_norm, dtype=np.int64)
    region[x_norm >= 1.0 / 3.0] = 1
    region[x_norm >= 2.0 / 3.0] = 2
    return region


def _geometry_scalar(pos: np.ndarray) -> np.ndarray:
    if pos.shape[1] > 3:
        return pos[:, 3].astype(np.float32)
    return pos[:, 1].astype(np.float32)


def _collect_spectral_features(
    dataset: str,
    root: Path,
    case_ids: list[int],
    spectral_checkpoint: str,
    out_dir: Path,
    sample_points: int,
    gpu: str,
) -> tuple[list[dict], dict[str, np.ndarray], dict[str, np.ndarray]]:
    cfg = DATASETS[dataset]
    exp = _build_exp(_preset_args(dataset, spectral=True, checkpoint=spectral_checkpoint, gpu=gpu))
    orig_dir = root / "analysis" / cfg["point_dir"] / cfg["baseline_point_dir"]
    spec_dir = root / "analysis" / cfg["point_dir"] / cfg["spectral_point_dir"]
    offset = int(getattr(exp.args, "ntrain", 0))
    wanted = set(case_ids)
    rows = []
    tsne_features = {"time": [], "frequency": [], "latent": []}
    tsne_labels = {"case": [], "condition": [], "x_region": [], "geometry_scalar": [], "mae_improvement": []}
    per_case_samples = max(1, sample_points // max(1, len(case_ids)))
    captured, restore = _patch_capture_layers(exp)
    try:
        with torch.no_grad():
            for local_case, (pos, fx, cond, y) in enumerate(exp.test_loader):
                gid = offset + local_case
                if gid not in wanted:
                    continue
                print(f"[Feature] {dataset} case {gid}", flush=True)
                captured.clear()
                pos = pos.cuda()
                fx = fx.cuda()
                cond = cond.cuda()
                y = y.cuda()
                pred, y_dec, aux, hidden = exp._forward_batch(
                    pos,
                    fx,
                    cond,
                    y=y,
                    apply_hodge=exp._should_apply_hodge("eval"),
                    return_stats=True,
                    return_hidden=True,
                )
                pos_np = _to_numpy(pos[0])
                cond_np = _to_numpy(cond[0, 0] if cond.ndim == 3 else cond[0])
                pred_np = _to_numpy(pred[0])
                target_np = _to_numpy(y_dec[0])
                spec_mae = np.mean(np.abs(pred_np - target_np), axis=1).astype(np.float32)
                baseline_npz = np.load(orig_dir / f"case_{gid:03d}.npz")
                existing_spec_npz = np.load(spec_dir / f"case_{gid:03d}.npz")
                baseline_mae = baseline_npz["point_mae"]
                if existing_spec_npz["point_mae"].shape == spec_mae.shape:
                    spec_mae = existing_spec_npz["point_mae"]
                improvement = baseline_mae - spec_mae
                prompt = getattr(exp, "_cached_prompt_used", None)
                debug = _debug_adapter(exp.patch_spectral_adapter, pos, cond, prompt)
                spec_case_dir = out_dir / "spectral_interpretability" / f"case_{gid:03d}"
                layer_case_dir = out_dir / "layer_interpretability" / f"case_{gid:03d}"
                spec_case_dir.mkdir(parents=True, exist_ok=True)
                layer_case_dir.mkdir(parents=True, exist_ok=True)
                _scatter_xz(
                    spec_case_dir / "mae_improvement_xz.png",
                    pos_np,
                    improvement,
                    f"{cfg['display']} case {gid}: MAE improvement",
                    cmap="coolwarm",
                    center_zero=True,
                )
                for name, value in debug["selected_maps"].items():
                    _scatter_xz(spec_case_dir / f"{name}_xz.png", pos_np, value, f"{cfg['display']} case {gid}: selected {name}")
                    rows.append(
                        {
                            "global_case_id": gid,
                            "group": "spectral_selected",
                            "feature": name,
                            "pearson_with_mae_improvement": _safe_corr(value, improvement),
                            "spearman_with_mae_improvement": _safe_spearman(value, improvement),
                            "pearson_with_spectral_mae": _safe_corr(value, spec_mae),
                            "spearman_with_spectral_mae": _safe_spearman(value, spec_mae),
                        }
                    )
                if debug.get("surface_mask") is not None:
                    _scatter_xz(spec_case_dir / "surface_mask_xz.png", pos_np, debug["surface_mask"], f"{cfg['display']} case {gid}: surface mask")
                for branch_name, branch in debug["branches"].items():
                    branch_dir = spec_case_dir / branch_name
                    branch_dir.mkdir(parents=True, exist_ok=True)
                    for name, value in branch["maps"].items():
                        _scatter_xz(branch_dir / f"{name}_xz.png", pos_np, value, f"{cfg['display']} case {gid}: {branch_name} {name}")
                        rows.append(
                            {
                                "global_case_id": gid,
                                "group": branch_name,
                                "feature": name,
                                "pearson_with_mae_improvement": _safe_corr(value, improvement),
                                "spearman_with_mae_improvement": _safe_spearman(value, improvement),
                                "pearson_with_spectral_mae": _safe_corr(value, spec_mae),
                                "spearman_with_spectral_mae": _safe_spearman(value, spec_mae),
                            }
                        )
                    _plot_freq_curve(branch_dir / "frequency_energy_curve.png", branch["freq"], f"{cfg['display']} case {gid}: {branch_name} energy")

                for key, value in sorted(captured.items()):
                    arr = value[0].numpy()
                    if arr.ndim == 2:
                        layer_value = np.sqrt(np.mean(arr * arr, axis=-1))
                    elif arr.ndim == 1:
                        layer_value = arr
                    else:
                        layer_value = arr.reshape(arr.shape[0], -1).mean(axis=-1)
                    _scatter_xz(layer_case_dir / f"{key}_xz.png", pos_np, layer_value, f"{cfg['display']} case {gid}: {key}")
                    rows.append(
                        {
                            "global_case_id": gid,
                            "group": "layer",
                            "feature": key,
                            "pearson_with_mae_improvement": _safe_corr(layer_value, improvement),
                            "spearman_with_mae_improvement": _safe_spearman(layer_value, improvement),
                            "pearson_with_spectral_mae": _safe_corr(layer_value, spec_mae),
                            "spearman_with_spectral_mae": _safe_spearman(layer_value, spec_mae),
                        }
                    )

                rng = np.random.default_rng(1000 + gid)
                take = min(per_case_samples, pos_np.shape[0])
                sample_idx = np.sort(rng.choice(pos_np.shape[0], size=take, replace=False))
                region = _x_region(pos_np)
                scalar = _geometry_scalar(pos_np)
                cond_label = "/".join(f"c{i}={value:g}" for i, value in enumerate(np.ravel(cond_np)))
                latent = torch.cat([debug["z"], hidden], dim=-1)
                tsne_features["time"].append(_to_numpy(debug["time_features"][0])[sample_idx])
                tsne_features["frequency"].append(_to_numpy(debug["freq_features"][0])[sample_idx])
                tsne_features["latent"].append(_to_numpy(latent[0])[sample_idx])
                tsne_labels["case"].extend([gid] * take)
                tsne_labels["condition"].extend([cond_label] * take)
                tsne_labels["x_region"].extend(region[sample_idx].astype(int).tolist())
                tsne_labels["geometry_scalar"].extend(scalar[sample_idx].astype(float).tolist())
                tsne_labels["mae_improvement"].extend(improvement[sample_idx].astype(float).tolist())
                np.savez_compressed(
                    spec_case_dir / "spectral_arrays.npz",
                    pos=pos_np,
                    cond=cond_np,
                    baseline_mae=baseline_mae,
                    spectral_mae=spec_mae,
                    mae_improvement=improvement,
                    geometry_scalar=scalar,
                    **debug["selected_maps"],
                )
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        restore()
    del exp
    torch.cuda.empty_cache()
    gc.collect()

    packed_features = {name: np.concatenate(parts, axis=0).astype(np.float32) for name, parts in tsne_features.items()}
    packed_labels = {
        "case": np.array(tsne_labels["case"], dtype=np.int64),
        "condition": np.array(tsne_labels["condition"], dtype=object),
        "x_region": np.array(tsne_labels["x_region"], dtype=np.int64),
        "geometry_scalar": np.array(tsne_labels["geometry_scalar"], dtype=np.float32),
        "mae_improvement": np.array(tsne_labels["mae_improvement"], dtype=np.float32),
    }
    _write_csv(
        out_dir / "spectral_interpretability" / "feature_correlations.csv",
        rows,
        [
            "global_case_id",
            "group",
            "feature",
            "pearson_with_mae_improvement",
            "spearman_with_mae_improvement",
            "pearson_with_spectral_mae",
            "spearman_with_spectral_mae",
        ],
    )
    return rows, packed_features, packed_labels


def _encode_labels(values: np.ndarray) -> tuple[np.ndarray, dict[int, str]]:
    uniques = sorted({str(v) for v in values.tolist()})
    mapping = {label: idx for idx, label in enumerate(uniques)}
    encoded = np.array([mapping[str(v)] for v in values.tolist()], dtype=np.int64)
    inv = {idx: label for label, idx in mapping.items()}
    return encoded, inv


def _knn_purity(x: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    if x.shape[0] <= k or len(np.unique(y)) < 2:
        return float("nan")
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(x)
    idx = nbrs.kneighbors(x, return_distance=False)[:, 1:]
    return float((y[idx] == y[:, None]).mean())


def _linear_probe_accuracy(x: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2 or x.shape[0] < 10:
        return float("nan")
    counts = np.bincount(y)
    stratify = y if np.all(counts[counts > 0] >= 2) else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        random_state=0,
        stratify=stratify,
    )
    clf = LogisticRegression(max_iter=1000, n_jobs=1)
    clf.fit(x_train, y_train)
    return float(clf.score(x_test, y_test))


def _plot_embedding(path: Path, emb: np.ndarray, color, title: str, categorical: bool = False, label_map: dict[int, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.4, 5.4))
    if categorical:
        color = np.asarray(color)
        for value in sorted(np.unique(color)):
            mask = color == value
            label = label_map.get(int(value), str(value)) if label_map else str(value)
            plt.scatter(emb[mask, 0], emb[mask, 1], s=5, alpha=0.55, linewidths=0, label=label)
        plt.legend(markerscale=2, fontsize=7, loc="best")
    else:
        sc = plt.scatter(emb[:, 0], emb[:, 1], c=color, s=5, alpha=0.65, linewidths=0, cmap="viridis")
        plt.colorbar(sc, shrink=0.84)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _tertile_bins(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    q1, q2 = np.nanquantile(values, [1.0 / 3.0, 2.0 / 3.0])
    bins = np.zeros(values.shape[0], dtype=np.int64)
    bins[values >= q1] = 1
    bins[values >= q2] = 2
    return bins


def _run_tsne(dataset: str, features: dict[str, np.ndarray], labels: dict[str, np.ndarray], out_dir: Path) -> list[dict]:
    cfg = DATASETS[dataset]
    out_tsne = out_dir / "tsne_feature_analysis"
    out_tsne.mkdir(parents=True, exist_ok=True)
    cond_y, cond_map = _encode_labels(labels["condition"])
    region_y = labels["x_region"].astype(np.int64)
    geometry_bin = _tertile_bins(labels["geometry_scalar"])
    improvement_bin = (labels["mae_improvement"] > np.median(labels["mae_improvement"])).astype(np.int64)
    metrics = []
    embeddings = {}
    for name, raw_x in features.items():
        scaler = StandardScaler()
        x = scaler.fit_transform(raw_x.astype(np.float64))
        n_components = max(2, min(30, x.shape[1], x.shape[0] - 1))
        x_reduced = PCA(n_components=n_components, random_state=0).fit_transform(x)
        perplexity = max(5, min(30, (x_reduced.shape[0] - 1) // 3))
        emb = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=0,
            max_iter=1000,
        ).fit_transform(x_reduced)
        embeddings[name] = emb.astype(np.float32)
        _plot_embedding(out_tsne / f"{name}_tsne_by_condition.png", emb, cond_y, f"{cfg['display']} {name}: condition groups", True, cond_map)
        _plot_embedding(out_tsne / f"{name}_tsne_by_x_region.png", emb, region_y, f"{cfg['display']} {name}: x-region groups", True, {0: "front", 1: "middle", 2: "rear"})
        _plot_embedding(out_tsne / f"{name}_tsne_by_geometry_scalar.png", emb, labels["geometry_scalar"], f"{cfg['display']} {name}: geometry scalar")
        _plot_embedding(out_tsne / f"{name}_tsne_by_mae_improvement.png", emb, labels["mae_improvement"], f"{cfg['display']} {name}: MAE improvement")
        for target_name, target in [
            ("condition", cond_y),
            ("x_region", region_y),
            ("geometry_bin", geometry_bin),
            ("improvement_bin", improvement_bin),
        ]:
            row = {
                "feature_set": name,
                "target": target_name,
                "silhouette": float("nan"),
                "knn_purity": _knn_purity(x_reduced, target),
                "linear_probe_accuracy": _linear_probe_accuracy(x_reduced, target),
            }
            if len(np.unique(target)) > 1 and x_reduced.shape[0] > len(np.unique(target)):
                row["silhouette"] = float(silhouette_score(x_reduced, target))
            metrics.append(row)
    np.savez_compressed(
        out_tsne / "tsne_arrays.npz",
        condition=labels["condition"].astype(str),
        condition_encoded=cond_y,
        x_region=region_y,
        geometry_scalar=labels["geometry_scalar"],
        geometry_bin=geometry_bin,
        mae_improvement=labels["mae_improvement"],
        improvement_bin=improvement_bin,
        time_features=features["time"],
        frequency_features=features["frequency"],
        latent_features=features["latent"],
        time_embedding=embeddings["time"],
        frequency_embedding=embeddings["frequency"],
        latent_embedding=embeddings["latent"],
    )
    _write_csv(out_tsne / "feature_metrics.csv", metrics)
    return metrics


def _best_metric(metrics: list[dict], target: str, metric_name: str) -> str:
    rows = [row for row in metrics if row["target"] == target and np.isfinite(float(row[metric_name]))]
    if not rows:
        return "n/a"
    best = max(rows, key=lambda row: float(row[metric_name]))
    return f"{best['feature_set']} ({metric_name}={float(best[metric_name]):.4f})"


def _top_correlations(rows: list[dict], group_prefix: str, n: int = 5) -> list[dict]:
    selected = [
        row
        for row in rows
        if row["group"].startswith(group_prefix) and np.isfinite(float(row["pearson_with_mae_improvement"]))
    ]
    selected.sort(key=lambda row: abs(float(row["pearson_with_mae_improvement"])), reverse=True)
    return selected[:n]


def _write_report(
    dataset: str,
    out_dir: Path,
    global_summary: dict,
    case_rows: list[dict],
    corr_rows: list[dict],
    tsne_metrics: list[dict],
    args: argparse.Namespace,
    case_ids: list[int],
    best_cases: set[int],
    worst_cases: set[int],
) -> None:
    cfg = DATASETS[dataset]
    best = [row for row in case_rows if row["case_kind"] == "best"]
    hard = [row for row in case_rows if row["case_kind"] == "hard"]
    best_improve = np.mean([row["mean_point_mae_improvement"] for row in best]) if best else float("nan")
    hard_improve = np.mean([row["mean_point_mae_improvement"] for row in hard]) if hard else float("nan")
    top_spec = _top_correlations(corr_rows, "spectral_selected")
    top_branch = _top_correlations(corr_rows, "hull") + _top_correlations(corr_rows, "nasa")
    top_layer = _top_correlations(corr_rows, "layer")
    direction = "improves" if global_summary["mean_abs_improvement"] > 0 else "does not improve"
    lines = [
        f"# {cfg['display']} Spectral Experiments",
        "",
        "## Global Effectiveness",
        f"- Cases improved: {global_summary['improved_cases']}/{global_summary['num_cases']}.",
        f"- Mean Rel-L2: GeoPT {global_summary['baseline_mean_rel_l2']:.6f} -> PatchSpectral {global_summary['spectral_mean_rel_l2']:.6f}.",
        f"- Mean relative improvement: {global_summary['mean_relative_improvement']:.4f}.",
        f"- Global takeaway: this best spectral checkpoint {direction} the dataset-level mean; inspect case studies for where it helps or hurts.",
        "- Figures: `global_effectiveness/case_rel_l2_scatter.png`, `global_effectiveness/channel_rel_l2_bars.png`, `global_effectiveness/condition_group_improvement_boxplot.png`.",
        "",
        "## Best / Hard Cases",
        f"- Selected case ids: {','.join(str(x) for x in case_ids)}.",
        f"- Best cases from comparison summary: {','.join(str(x) for x in sorted(best_cases))}; mean point-MAE improvement among selected best cases: {best_improve:.6f}.",
        f"- Hard/worst cases from comparison summary: {','.join(str(x) for x in sorted(worst_cases))}; mean point-MAE improvement among selected hard cases: {hard_improve:.6f}.",
        "- Each case folder contains baseline/spectral MAE, improvement heatmap, channel MAE, and top improved/worsened point overlay.",
        "",
        "## Spectral Interpretability",
        "- Top selected spectral-map correlations with point MAE improvement:",
    ]
    for row in top_spec:
        lines.append(
            f"  - case {row['global_case_id']} `{row['feature']}`: Pearson {float(row['pearson_with_mae_improvement']):.4f}, Spearman {float(row['spearman_with_mae_improvement']):.4f}"
        )
    lines.append("- Branch-specific maps and frequency curves are saved under each case to connect DCT/Haar coefficient changes with spatial error changes.")
    if top_branch:
        lines.append("- Top branch-specific correlations:")
        for row in top_branch[:5]:
            lines.append(
                f"  - case {row['global_case_id']} `{row['group']}/{row['feature']}`: Pearson {float(row['pearson_with_mae_improvement']):.4f}"
            )
    lines.extend(
        [
            "",
            "## Layer Interpretability",
            "- Top layer/output residual correlations with point MAE improvement:",
        ]
    )
    for row in top_layer:
        lines.append(
            f"  - case {row['global_case_id']} `{row['feature']}`: Pearson {float(row['pearson_with_mae_improvement']):.4f}, Spearman {float(row['spearman_with_mae_improvement']):.4f}"
        )
    lines.extend(
        [
            "",
            "## t-SNE / Feature Analysis",
            f"- Best condition separation by linear probe: {_best_metric(tsne_metrics, 'condition', 'linear_probe_accuracy')}.",
            f"- Best x-region separation by kNN purity: {_best_metric(tsne_metrics, 'x_region', 'knn_purity')}.",
            f"- Best geometry-bin separation by linear probe: {_best_metric(tsne_metrics, 'geometry_bin', 'linear_probe_accuracy')}.",
            f"- Best improvement-bin separation by linear probe: {_best_metric(tsne_metrics, 'improvement_bin', 'linear_probe_accuracy')}.",
            "- Compare paired time/frequency/latent panels to judge whether frequency-domain stats organize conditions and improvement regions more cleanly than time-domain patch stats.",
            "",
            "## Run Metadata",
            f"- Baseline checkpoint: `{cfg['baseline_checkpoint']}`.",
            f"- Spectral checkpoint: `{cfg['spectral_checkpoint']}`.",
            f"- Output root: `{args.output_root}`.",
            f"- Sample points for t-SNE: `{args.sample_points}`.",
        ]
    )
    (out_dir / "analysis_report.md").write_text("\n".join(lines) + "\n")


def _run_dataset(dataset: str, args: argparse.Namespace) -> dict:
    cfg = DATASETS[dataset]
    root = Path.cwd()
    out_dir = Path(args.output_root) / cfg.get("output_name", dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    explicit = args.case_ids if args.case_ids else None
    case_ids, best_cases, worst_cases = _select_cases(root, cfg, explicit)
    print(f"[{dataset}] cases={case_ids}", flush=True)
    print(f"[{dataset} 1/5] Global effectiveness plots", flush=True)
    global_summary = _plot_global_effectiveness(dataset, root, out_dir)
    print(f"[{dataset} 2/5] Case studies", flush=True)
    case_rows = _case_studies(dataset, root, case_ids, best_cases, worst_cases, out_dir)
    print(f"[{dataset} 3/5] Spectral and layer feature extraction", flush=True)
    corr_rows, features, labels = _collect_spectral_features(
        dataset,
        root,
        case_ids,
        cfg["spectral_checkpoint"],
        out_dir,
        args.sample_points,
        args.gpu,
    )
    print(f"[{dataset} 4/5] t-SNE and feature metrics", flush=True)
    tsne_metrics = _run_tsne(dataset, features, labels, out_dir)
    print(f"[{dataset} 5/5] Writing report", flush=True)
    _write_report(dataset, out_dir, global_summary, case_rows, corr_rows, tsne_metrics, args, case_ids, best_cases, worst_cases)
    return {
        "dataset": dataset,
        "output_dir": str(out_dir),
        "global_summary": global_summary,
        "case_ids": case_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PatchSpectral analysis for non-AirCraft datasets with existing best comparisons.")
    parser.add_argument("--datasets", default="nasa,dtchull", help="comma-separated dataset names: nasa,dtchull,dtchull_paper")
    parser.add_argument("--case_ids", default="", help="optional comma-separated case ids applied to every dataset")
    parser.add_argument("--output_root", default="analysis/multidataset_spectral_experiments")
    parser.add_argument("--sample_points", type=int, default=5000)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    requested = [part.strip() for part in args.datasets.split(",") if part.strip()]
    unknown = [name for name in requested if name not in DATASETS]
    if unknown:
        raise ValueError(f"unsupported datasets: {unknown}; available={sorted(DATASETS)}")
    summaries = []
    for dataset in requested:
        summaries.append(_run_dataset(dataset, args))
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run_summary.json").open("w") as handle:
        json.dump(summaries, handle, indent=2)
    print(f"[Saved] {root}", flush=True)


if __name__ == "__main__":
    main()
