#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import gc
import importlib
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from aircraft_case_eval import _load_checkpoint_compat, _set_eval_modules


def _preset_args(dataset: str, spectral: bool, checkpoint: str, gpu: str) -> list[str]:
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
    if dataset == "nasa":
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
            "0",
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
    if dataset == "dtchull":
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
    raise ValueError("dataset must be one of [nasa, dtchull]")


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


def _patch_capture(exp):
    captured = {}
    adapter = getattr(exp, "patch_spectral_adapter", None)
    if adapter is None:
        return captured, lambda: None

    orig_fuse = adapter.fuse
    orig_output = adapter.output_residual

    def fuse(layer_idx, hidden, z):
        hidden_out, delta = orig_fuse(layer_idx, hidden, z)
        captured[f"delta_l{layer_idx}"] = delta.detach().cpu()
        return hidden_out, delta

    def output_residual(z):
        delta = orig_output(z)
        captured["output_residual"] = delta.detach().cpu()
        return delta

    adapter.fuse = fuse
    adapter.output_residual = output_residual

    def restore():
        adapter.fuse = orig_fuse
        adapter.output_residual = orig_output

    return captured, restore


def _extract_cases(exp, case_ids: list[int], sample_points: int):
    offset = int(getattr(exp.args, "ntrain", 0))
    wanted = set(case_ids)
    out = {}
    captured, restore = _patch_capture(exp)
    try:
        with torch.no_grad():
            for local_case, (pos, fx, cond, y) in enumerate(exp.test_loader):
                gid = offset + local_case
                if gid not in wanted:
                    continue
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
                pred_np = pred[0].detach().cpu().numpy().astype(np.float32)
                y_np = y_dec[0].detach().cpu().numpy().astype(np.float32)
                pos_np = pos[0].detach().cpu().numpy().astype(np.float32)
                diff = pred_np - y_np
                point_mae = np.mean(np.abs(diff), axis=1).astype(np.float32)
                target_l2 = np.maximum(np.linalg.norm(y_np, axis=1), 1e-8)
                point_rel = (np.linalg.norm(diff, axis=1) / target_l2).astype(np.float32)
                rng = np.random.default_rng(0)
                n = pos_np.shape[0]
                take = min(sample_points, n)
                sample_idx = np.sort(rng.choice(n, size=take, replace=False))
                case = {
                    "pos": pos_np,
                    "cond": cond[0].detach().cpu().numpy().astype(np.float32),
                    "pred": pred_np,
                    "target": y_np,
                    "point_mae": point_mae,
                    "point_rel": point_rel,
                    "hidden_sample": hidden[0, sample_idx].detach().cpu().numpy().astype(np.float32),
                    "sample_idx": sample_idx.astype(np.int64),
                }
                patch_z = getattr(exp, "_cached_patch_spectral_z", None)
                if patch_z is not None:
                    case["patch_z_norm"] = patch_z[0].detach().pow(2).mean(dim=-1).sqrt().cpu().numpy().astype(np.float32)
                for key, value in captured.items():
                    if value.ndim == 3:
                        case[f"{key}_norm"] = value[0].pow(2).mean(dim=-1).sqrt().numpy().astype(np.float32)
                    elif value.ndim == 2:
                        case[f"{key}_norm"] = value[0].abs().numpy().astype(np.float32)
                out[gid] = case
    finally:
        restore()
    return out


def _pca2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return (x @ vt[:2].T).astype(np.float32)


def _scatter(path: Path, pos: np.ndarray, value: np.ndarray, title: str, cmap: str = "viridis", center_zero: bool = False, max_points: int = 12000):
    rng = np.random.default_rng(1)
    n = pos.shape[0]
    if n > max_points:
        idx = np.sort(rng.choice(n, size=max_points, replace=False))
        pos = pos[idx]
        value = value[idx]
    plt.figure(figsize=(7.5, 5.5))
    kwargs = {}
    if center_zero:
        vmax = np.nanquantile(np.abs(value), 0.98)
        kwargs.update(vmin=-vmax, vmax=vmax)
    else:
        kwargs.update(vmin=np.nanquantile(value, 0.02), vmax=np.nanquantile(value, 0.98))
    sc = plt.scatter(pos[:, 0], pos[:, 2], c=value, s=2, cmap=cmap, linewidths=0, **kwargs)
    plt.colorbar(sc, shrink=0.85)
    plt.xlabel("x")
    plt.ylabel("z")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _plot_pca(path: Path, base_hidden: np.ndarray, spec_hidden: np.ndarray, title: str):
    merged = np.concatenate([base_hidden, spec_hidden], axis=0)
    emb = _pca2(merged)
    n = base_hidden.shape[0]
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(emb[:n, 0], emb[:n, 1], s=4, alpha=0.45, label="baseline")
    plt.scatter(emb[n:, 0], emb[n:, 1], s=4, alpha=0.45, label="spectral")
    plt.legend()
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    av = a[mask] - a[mask].mean()
    bv = b[mask] - b[mask].mean()
    denom = np.sqrt((av * av).sum() * (bv * bv).sum())
    if denom <= 1e-12:
        return float("nan")
    return float((av * bv).sum() / denom)


def _write_visuals(dataset: str, base_cases: dict, spec_cases: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    corr_rows = []
    for gid in sorted(set(base_cases) & set(spec_cases)):
        base = base_cases[gid]
        spec = spec_cases[gid]
        case_dir = out_dir / f"case_{gid:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        pos = spec["pos"]
        improvement = base["point_mae"] - spec["point_mae"]
        _scatter(case_dir / "baseline_mae_xz.png", pos, base["point_mae"], f"{dataset} case {gid}: baseline point MAE")
        _scatter(case_dir / "spectral_mae_xz.png", pos, spec["point_mae"], f"{dataset} case {gid}: spectral point MAE")
        _scatter(case_dir / "mae_improvement_xz.png", pos, improvement, f"{dataset} case {gid}: MAE improvement (baseline - spectral)", cmap="coolwarm", center_zero=True)
        if "patch_z_norm" in spec:
            _scatter(case_dir / "patch_z_norm_xz.png", pos, spec["patch_z_norm"], f"{dataset} case {gid}: patch spectral z norm")
            corr_rows.append({"case": gid, "feature": "patch_z_norm", "corr_with_mae_improvement": _corr(spec["patch_z_norm"], improvement), "corr_with_spectral_mae": _corr(spec["patch_z_norm"], spec["point_mae"])})
        for key, value in sorted(spec.items()):
            if key.endswith("_norm") and key not in {"patch_z_norm"}:
                _scatter(case_dir / f"{key}_xz.png", pos, value, f"{dataset} case {gid}: {key}")
                corr_rows.append({"case": gid, "feature": key, "corr_with_mae_improvement": _corr(value, improvement), "corr_with_spectral_mae": _corr(value, spec["point_mae"])})
        _plot_pca(case_dir / "penultimate_hidden_pca.png", base["hidden_sample"], spec["hidden_sample"], f"{dataset} case {gid}: penultimate hidden PCA")
        np.savez_compressed(
            case_dir / "viz_arrays.npz",
            pos=pos,
            cond=spec["cond"],
            baseline_mae=base["point_mae"],
            spectral_mae=spec["point_mae"],
            mae_improvement=improvement,
            patch_z_norm=spec.get("patch_z_norm", np.array([], dtype=np.float32)),
        )
    with open(out_dir / "feature_correlations.csv", "w", newline="") as handle:
        fieldnames = ["case", "feature", "corr_with_mae_improvement", "corr_with_spectral_mae"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(corr_rows)


def main():
    parser = argparse.ArgumentParser(description="Visualize spectral intermediate features against baseline.")
    parser.add_argument("--dataset", choices=["nasa", "dtchull"], required=True)
    parser.add_argument("--case_ids", required=True)
    parser.add_argument("--baseline_checkpoint", required=True)
    parser.add_argument("--spectral_checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--sample_points", type=int, default=5000)
    args = parser.parse_args()

    case_ids = [int(part.strip()) for part in args.case_ids.split(",") if part.strip()]
    base_exp = _build_exp(_preset_args(args.dataset, False, args.baseline_checkpoint, args.gpu))
    base_cases = _extract_cases(base_exp, case_ids, args.sample_points)
    del base_exp
    torch.cuda.empty_cache()
    gc.collect()

    spec_exp = _build_exp(_preset_args(args.dataset, True, args.spectral_checkpoint, args.gpu))
    spec_cases = _extract_cases(spec_exp, case_ids, args.sample_points)
    del spec_exp
    torch.cuda.empty_cache()
    gc.collect()

    _write_visuals(args.dataset, base_cases, spec_cases, Path(args.output_dir))
    print(f"[Saved] {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
