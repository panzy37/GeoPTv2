#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np


REPO_ROOT = Path("/home/panziyu/GeoPTv2/GeoPT")
OUT_DIR = REPO_ROOT / "analysis" / "dtchull_repair"
LOG_DIR = OUT_DIR / "logs"
STANDALONE_LOG = REPO_ROOT / "analysis" / "dtchull_fusion_position_ablation" / "logs" / "l0.log"
PREVIOUS_COMBO_LOG = REPO_ROOT / "analysis" / "copartner_sota_fusion" / "logs" / "dtchull_l0_learnabledyn_fusion.log"
VARIATIONAL_CURVE = REPO_ROOT / "training_logs" / "hull_geopt_variational_prompt_test_loss.npy"

TEST_RE = re.compile(r"test (rel_err|mse|mae):([0-9eE+\-.]+)")
VAL_RE = re.compile(r"^rel_err:([0-9eE+\-.]+)")
EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\b")

VARIANTS = [
    ("r1_copartner_h128_l0_gate07_lr3e4_dir0", "coauthor fusion, hidden128, l0, no direction aux, lr=3e-4, gate init=0.7"),
    ("r2_copartner_h128_l0_phys_w5e3_g1e3", "coauthor fusion, hidden128, l0, no direction aux, + DTCHull wall/global physics"),
    ("r3_variational_patchspectral_l0", "variational prompt field + PatchSpectral l0"),
]


def safe_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def rel_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_log(path: Path) -> dict:
    out = {
        "log": rel_path(path),
        "exists": path.exists(),
        "epochs_completed": 0,
        "final_val_rel_err": math.nan,
        "best_val_rel_err": math.nan,
        "best_val_epoch": -1,
        "full_rel_err": math.nan,
        "full_mse": math.nan,
        "full_mae": math.nan,
    }
    if not path.exists():
        return out

    groups = []
    current = None
    max_epoch = -1
    val_values: list[tuple[int, float]] = []
    current_epoch = -1
    for line in path.read_text(errors="ignore").splitlines():
        epoch_match = EPOCH_RE.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
            max_epoch = max(max_epoch, current_epoch)
        val_match = VAL_RE.search(line)
        if val_match and not line.startswith("test "):
            val = safe_float(val_match.group(1))
            out["final_val_rel_err"] = val
            val_values.append((current_epoch, val))
        test_match = TEST_RE.search(line)
        if not test_match:
            continue
        key, value = test_match.groups()
        if key == "rel_err":
            current = {"rel_err": safe_float(value), "mse": math.nan, "mae": math.nan}
            groups.append(current)
        elif current is not None:
            current[key] = safe_float(value)

    out["epochs_completed"] = max_epoch + 1 if max_epoch >= 0 else 0
    if val_values:
        epoch, val = min(val_values, key=lambda item: item[1])
        out["best_val_epoch"] = epoch
        out["best_val_rel_err"] = val
    if groups:
        full = groups[-1]
        out["full_rel_err"] = full.get("rel_err", math.nan)
        out["full_mse"] = full.get("mse", math.nan)
        out["full_mae"] = full.get("mae", math.nan)
    return out


def parse_curve(path: Path) -> dict:
    out = {
        "exists": path.exists(),
        "best_val_rel_err": math.nan,
        "best_val_epoch": -1,
        "final_val_rel_err": math.nan,
    }
    if not path.exists():
        return out
    arr = np.asarray(np.load(path), dtype=float)
    if arr.size:
        out["best_val_epoch"] = int(np.nanargmin(arr))
        out["best_val_rel_err"] = float(np.nanmin(arr))
        out["final_val_rel_err"] = float(arr[-1])
    return out


def delta(value: float, ref: float) -> float:
    if math.isnan(value) or math.isnan(ref):
        return math.nan
    return value - ref


def improvement(value: float, ref: float) -> float:
    if math.isnan(value) or math.isnan(ref) or ref == 0:
        return math.nan
    return (ref - value) / ref


def fmt(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.10g}"


def make_row(name: str, note: str, result: dict, standalone: dict, previous_combo: dict) -> dict:
    return {
        "variant": name,
        "note": note,
        "standalone_full_rel_err": standalone["full_rel_err"],
        "previous_combo_full_rel_err": previous_combo["full_rel_err"],
        "variant_full_rel_err": result["full_rel_err"],
        "delta_vs_standalone": delta(result["full_rel_err"], standalone["full_rel_err"]),
        "relative_improvement_vs_standalone": improvement(result["full_rel_err"], standalone["full_rel_err"]),
        "delta_vs_previous_combo": delta(result["full_rel_err"], previous_combo["full_rel_err"]),
        "relative_improvement_vs_previous_combo": improvement(result["full_rel_err"], previous_combo["full_rel_err"]),
        "standalone_full_mae": standalone["full_mae"],
        "previous_combo_full_mae": previous_combo["full_mae"],
        "variant_full_mae": result["full_mae"],
        "standalone_full_mse": standalone["full_mse"],
        "previous_combo_full_mse": previous_combo["full_mse"],
        "variant_full_mse": result["full_mse"],
        "epochs_completed": result["epochs_completed"],
        "best_val_epoch": result["best_val_epoch"],
        "best_val_rel_err": result["best_val_rel_err"],
        "final_val_rel_err": result["final_val_rel_err"],
        "log": result["log"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    standalone = parse_log(STANDALONE_LOG)
    previous_combo = parse_log(PREVIOUS_COMBO_LOG)
    variational_curve = parse_curve(VARIATIONAL_CURVE)

    rows = [
        make_row(
            "standalone_patchspectral_l0",
            "reference: standalone DTCHull PatchSpectral l0",
            standalone,
            standalone,
            previous_combo,
        ),
        make_row(
            "previous_dtchull_l0_learnabledyn_fusion",
            "reference: previous direct coauthor fusion + PatchSpectral l0",
            previous_combo,
            standalone,
            previous_combo,
        ),
    ]
    for variant, note in VARIANTS:
        rows.append(make_row(variant, note, parse_log(LOG_DIR / f"{variant}.log"), standalone, previous_combo))

    csv_path = OUT_DIR / "dtchull_repair_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ranked = sorted(
        [row for row in rows if not math.isnan(row["variant_full_rel_err"])],
        key=lambda row: row["variant_full_rel_err"],
    )
    md_path = OUT_DIR / "dtchull_repair_summary.md"
    lines = [
        "# DTCHull Repair Experiments",
        "",
        f"Standalone PatchSpectral l0 full mesh rel err: `{fmt(standalone['full_rel_err'])}`, "
        f"MAE: `{fmt(standalone['full_mae'])}`, MSE: `{fmt(standalone['full_mse'])}`.",
        f"Previous coauthor fusion + PatchSpectral l0 full mesh rel err: `{fmt(previous_combo['full_rel_err'])}`.",
        f"Existing variational prompt sampled best rel err: `{fmt(variational_curve['best_val_rel_err'])}` "
        f"at epoch `{variational_curve['best_val_epoch']}`, final sampled rel err: `{fmt(variational_curve['final_val_rel_err'])}`.",
        "",
        "| Rank | Variant | Rel Err | vs Standalone | Improve vs Standalone | vs Previous Combo | MAE | MSE | Best Sampled | Note |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            "| {rank} | {variant} | {rel} | {d_standalone} | {i_standalone} | {d_combo} | {mae} | {mse} | {best_val} | {note} |".format(
                rank=rank,
                variant=row["variant"],
                rel=fmt(row["variant_full_rel_err"]),
                d_standalone=fmt(row["delta_vs_standalone"]),
                i_standalone=fmt(row["relative_improvement_vs_standalone"]),
                d_combo=fmt(row["delta_vs_previous_combo"]),
                mae=fmt(row["variant_full_mae"]),
                mse=fmt(row["variant_full_mse"]),
                best_val=fmt(row["best_val_rel_err"]),
                note=row["note"],
            )
        )
    md_path.write_text("\n".join(lines) + "\n")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
