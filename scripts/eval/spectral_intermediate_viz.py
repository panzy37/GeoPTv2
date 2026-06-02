#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from spectral_feature_viz import _build_exp, _preset_args


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float32)


def _energy(x: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    return x.pow(2).mean(dim=dims).sqrt()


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


def _scatter(path: Path, pos: np.ndarray, value: np.ndarray, title: str, cmap: str = "viridis", center_zero: bool = False):
    rng = np.random.default_rng(7)
    if pos.shape[0] > 12000:
        take = np.sort(rng.choice(pos.shape[0], size=12000, replace=False))
        pos = pos[take]
        value = value[take]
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


def _plot_freq_bar(path: Path, freq: dict[str, np.ndarray], title: str, low_freq_modes: int):
    x = np.arange(next(iter(freq.values())).shape[0])
    plt.figure(figsize=(8.5, 4.5))
    for name, values in freq.items():
        plt.plot(x, values, marker="o", linewidth=1.6, label=name)
    if low_freq_modes > 0:
        plt.axvspan(-0.5, low_freq_modes - 0.5, color="orange", alpha=0.12, label="adapted low modes")
    plt.xlabel("frequency index")
    plt.ylabel("mean RMS over points/channels")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _plot_channel_bar(path: Path, channel_values: np.ndarray, title: str):
    x = np.arange(channel_values.shape[0])
    plt.figure(figsize=(8.5, 4.0))
    plt.bar(x, channel_values)
    plt.xlabel("q channel")
    plt.ylabel("mean |IDCT/Wavelet output change|")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _plot_point_matrices(path: Path, matrices: dict[str, np.ndarray], title: str):
    names = list(matrices)
    fig, axes = plt.subplots(1, len(names), figsize=(4.3 * len(names), 3.8), squeeze=False)
    for ax, name in zip(axes[0], names):
        value = matrices[name]
        vmax = np.nanquantile(np.abs(value), 0.98)
        if vmax <= 1e-12:
            vmax = 1.0
        im = ax.imshow(value, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(name)
        ax.set_xlabel("q channel")
        ax.set_ylabel("frequency / patch index")
        fig.colorbar(im, ax=ax, shrink=0.78)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _adapt_debug(adapter, q, cond, transform, norm, freq_adapter):
    coeff = torch.einsum("rk,bnkc->bnrc", transform, q)
    cond_feat = adapter._condition_features(cond, dtype=q.dtype, device=q.device)
    cond_bias = adapter.cond_proj(cond_feat)[:, None, None, :]
    raw_delta = freq_adapter(norm(coeff) + cond_bias)
    if 0 < adapter.low_freq_modes < coeff.shape[2]:
        delta = torch.zeros_like(raw_delta)
        delta[:, :, : adapter.low_freq_modes, :] = raw_delta[:, :, : adapter.low_freq_modes, :]
    else:
        delta = raw_delta
    coeff_out = coeff + delta
    q_out = torch.einsum("rm,bnrc->bnmc", transform, coeff_out)
    return coeff, delta, coeff_out, q_out


def _selected_point_matrices(q, coeff, delta, q_out, point_indices: dict[str, int]) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    q_delta = q_out - q
    for name, idx in point_indices.items():
        out[name] = {
            "Q": _to_numpy(q[0, idx]),
            "Coeff": _to_numpy(coeff[0, idx]),
            "DeltaCoeff": _to_numpy(delta[0, idx]),
            "Qout-Q": _to_numpy(q_delta[0, idx]),
        }
    return out


def _branch_debug(adapter, q, cond, transform, norm, freq_adapter, point_indices: dict[str, int]):
    coeff, delta, coeff_out, q_out = _adapt_debug(adapter, q, cond, transform, norm, freq_adapter)
    q_delta = q_out - q
    maps = {
        "q_energy": _to_numpy(_energy(q, dims=(2, 3))[0]),
        "coeff_low_energy": _to_numpy(_energy(coeff[:, :, : max(1, min(adapter.low_freq_modes or 1, coeff.shape[2])), :], dims=(2, 3))[0]),
        "coeff_high_energy": _to_numpy(_energy(coeff[:, :, max(1, min(adapter.low_freq_modes or 1, coeff.shape[2])) :, :], dims=(2, 3))[0]),
        "delta_coeff_energy": _to_numpy(_energy(delta, dims=(2, 3))[0]),
        "q_change_energy": _to_numpy(_energy(q_delta, dims=(2, 3))[0]),
        "q_out_energy": _to_numpy(_energy(q_out, dims=(2, 3))[0]),
    }
    freq = {
        "coeff": _to_numpy(_energy(coeff, dims=(1, 3))[0]),
        "delta": _to_numpy(_energy(delta, dims=(1, 3))[0]),
        "coeff_out": _to_numpy(_energy(coeff_out, dims=(1, 3))[0]),
    }
    channel_change = _to_numpy(q_delta.abs().mean(dim=(0, 1, 2)))
    point_mats = _selected_point_matrices(q, coeff, delta, q_out, point_indices)
    return maps, freq, channel_change, point_mats, q_out


def _debug_adapter(adapter, pos, cond, prompt, point_indices: dict[str, int]):
    rotation = __import__("utils.condition_frame", fromlist=["build_condition_frame"]).build_condition_frame(
        cond, adapter.dynamics, dtype=pos.dtype, device=pos.device
    )
    transform_position_features = __import__("utils.condition_frame", fromlist=["transform_position_features"]).transform_position_features
    aligned_pos = transform_position_features(pos, rotation)
    with torch.no_grad():
        indices = adapter._chunked_knn(aligned_pos[:, :, :3])
    parts = adapter._patch_components(aligned_pos, indices, prompt=prompt)
    raw_parts = adapter._patch_components(pos, indices, prompt=prompt)
    dct = adapter.dct.to(device=pos.device, dtype=pos.dtype)
    haar = adapter.haar.to(device=pos.device, dtype=pos.dtype)
    result = {"branches": {}, "z": None, "surface_mask": None}

    if adapter.dynamics == "nasa":
        q = adapter._build_q_nasa(parts, cond, raw_parts=raw_parts)
        transform = adapter._select_transform("dct", dct, haar)
        norm, freq_adapter = adapter._select_norm_adapter("dct")
        maps, freq, chg, mats, q_out = _branch_debug(adapter, q, cond, transform, norm, freq_adapter, point_indices)
        result["branches"]["nasa_dct"] = {"maps": maps, "freq": freq, "channel_change": chg, "point_matrices": mats}
        result["z"] = adapter._pool_standard(q_out)
        return result

    if adapter.dynamics == "hull":
        q_surface = adapter._build_q_hull_surface(parts)
        q_volume = adapter._build_q_hull_volume(parts)
        surf_maps, surf_freq, surf_chg, surf_mats, q_surface_out = _branch_debug(
            adapter, q_surface, cond, dct, adapter.dct_norm, adapter.dct_adapter, point_indices
        )
        vol_maps, vol_freq, vol_chg, vol_mats, q_volume_out = _branch_debug(
            adapter, q_volume, cond, haar, adapter.volume_wave_norm, adapter.volume_wave_adapter, point_indices
        )
        mask = parts["surface_mask"][:, :, 0]
        mask_np = _to_numpy(mask[0])
        selected_maps = {}
        for key in surf_maps:
            selected_maps[key] = mask_np * surf_maps[key] + (1.0 - mask_np) * vol_maps[key]
        z_surface = adapter._pool_standard(q_surface_out)
        z_volume = adapter._pool_standard(q_volume_out)
        result["branches"]["hull_surface_dct"] = {
            "maps": surf_maps,
            "freq": surf_freq,
            "channel_change": surf_chg,
            "point_matrices": surf_mats,
        }
        result["branches"]["hull_volume_haar"] = {
            "maps": vol_maps,
            "freq": vol_freq,
            "channel_change": vol_chg,
            "point_matrices": vol_mats,
        }
        result["branches"]["hull_selected"] = {"maps": selected_maps, "freq": {}, "channel_change": np.array([]), "point_matrices": {}}
        result["z"] = mask[:, :, None] * z_surface + (1.0 - mask[:, :, None]) * z_volume
        result["surface_mask"] = mask_np
        return result

    raise ValueError("This intermediate visualizer currently supports nasa and dtchull patch spectral adapters.")


def _run_case(exp, gid: int):
    offset = int(getattr(exp.args, "ntrain", 0))
    with torch.no_grad():
        for local_case, (pos, fx, cond, y) in enumerate(exp.test_loader):
            if offset + local_case != gid:
                continue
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
            pred_np = _to_numpy(pred[0])
            y_np = _to_numpy(y_dec[0])
            point_mae = np.mean(np.abs(pred_np - y_np), axis=1).astype(np.float32)
            return {
                "pos": pos,
                "fx": fx,
                "cond": cond,
                "prompt": getattr(exp, "_cached_prompt_used", None),
                "pred": pred_np,
                "target": y_np,
                "point_mae": point_mae,
            }
    raise ValueError(f"case {gid} not found")


def _write_case(dataset: str, gid: int, base, spec, debug, out_dir: Path):
    case_dir = out_dir / f"case_{gid:03d}"
    case_dir.mkdir(parents=True, exist_ok=True)
    pos_np = _to_numpy(spec["pos"][0])
    improvement = base["point_mae"] - spec["point_mae"]
    best_idx = int(np.nanargmax(improvement))
    worst_idx = int(np.nanargmin(improvement))

    _scatter(case_dir / "00_mae_improvement_xz.png", pos_np, improvement, f"{dataset} case {gid}: MAE improvement", cmap="coolwarm", center_zero=True)
    if debug.get("z") is not None:
        z_norm = _to_numpy(debug["z"][0].pow(2).mean(dim=-1).sqrt())
        _scatter(case_dir / "01_middle_z_norm_xz.png", pos_np, z_norm, f"{dataset} case {gid}: pooled spectral z norm")

    rows = []
    for branch_name, branch in debug["branches"].items():
        branch_dir = case_dir / branch_name
        branch_dir.mkdir(parents=True, exist_ok=True)
        for map_name, value in branch["maps"].items():
            _scatter(branch_dir / f"{map_name}_xz.png", pos_np, value, f"{dataset} case {gid}: {branch_name} {map_name}")
            rows.append(
                {
                    "case": gid,
                    "branch": branch_name,
                    "feature": map_name,
                    "corr_with_mae_improvement": _corr(value, improvement),
                    "corr_with_spectral_mae": _corr(value, spec["point_mae"]),
                }
            )
        if branch["freq"]:
            _plot_freq_bar(
                branch_dir / "freq_energy_before_delta_after.png",
                branch["freq"],
                f"{dataset} case {gid}: {branch_name} frequency-domain energy",
                low_freq_modes=int(debug.get("low_freq_modes", 0)),
            )
        if branch["channel_change"].size:
            _plot_channel_bar(
                branch_dir / "q_channel_change_after_inverse.png",
                branch["channel_change"],
                f"{dataset} case {gid}: {branch_name} channel change after inverse transform",
            )
        for point_name, matrices in branch["point_matrices"].items():
            _plot_point_matrices(
                branch_dir / f"{point_name}_point_matrices.png",
                matrices,
                f"{dataset} case {gid}: {branch_name} {point_name} point",
            )

    if debug.get("surface_mask") is not None:
        _scatter(case_dir / "surface_mask_xz.png", pos_np, debug["surface_mask"], f"{dataset} case {gid}: surface mask")

    np.savez_compressed(
        case_dir / "intermediate_arrays.npz",
        pos=pos_np,
        baseline_mae=base["point_mae"],
        spectral_mae=spec["point_mae"],
        mae_improvement=improvement,
        best_idx=np.array([best_idx], dtype=np.int64),
        worst_idx=np.array([worst_idx], dtype=np.int64),
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Visualize true patch spectral intermediate tensors.")
    parser.add_argument("--dataset", choices=["nasa", "dtchull"], required=True)
    parser.add_argument("--case_ids", required=True)
    parser.add_argument("--baseline_checkpoint", required=True)
    parser.add_argument("--spectral_checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    case_ids = [int(part.strip()) for part in args.case_ids.split(",") if part.strip()]
    base_exp = _build_exp(_preset_args(args.dataset, False, args.baseline_checkpoint, "0"))
    spec_exp = _build_exp(_preset_args(args.dataset, True, args.spectral_checkpoint, "0"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for gid in case_ids:
        base = _run_case(base_exp, gid)
        spec = _run_case(spec_exp, gid)
        improvement = base["point_mae"] - spec["point_mae"]
        point_indices = {"best_improved": int(np.nanargmax(improvement)), "worst_worsened": int(np.nanargmin(improvement))}
        with torch.no_grad():
            debug = _debug_adapter(
                spec_exp.patch_spectral_adapter,
                spec["pos"],
                spec["cond"],
                spec["prompt"],
                point_indices,
            )
        debug["low_freq_modes"] = spec_exp.patch_spectral_adapter.low_freq_modes
        rows.extend(_write_case(args.dataset, gid, base, spec, debug, out_dir))
        torch.cuda.empty_cache()
        gc.collect()
    with open(out_dir / "intermediate_correlations.csv", "w", newline="") as handle:
        fieldnames = ["case", "branch", "feature", "corr_with_mae_improvement", "corr_with_spectral_mae"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Saved] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
