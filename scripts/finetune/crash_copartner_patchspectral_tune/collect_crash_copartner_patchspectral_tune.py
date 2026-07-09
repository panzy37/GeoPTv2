#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "analysis" / "crash_copartner_patchspectral_tune"
LOG_DIR = OUT_DIR / "logs"

VARIANTS = [
    ("c1_f2_fused_patchmanual", "f2 online OHEM; fused backbone prompt; manual detached PatchSpectral prompt"),
    ("c2_f2_fused_patchmanual_h128", "c1 with learnable hidden 128 and fusion hidden 64"),
    ("c3_f2_learnable_patchmanual", "f2 online OHEM; learnable backbone prompt; manual detached PatchSpectral prompt"),
    ("c4_f1_soft_fused_patchmanual", "soft-OHEM f1 base; fused backbone prompt; manual detached PatchSpectral prompt"),
]

REFERENCES = [
    (
        "crash_f2_online_repartition_ohem",
        "current crash SOTA: dynamic m3 hard-OHEM with online windows",
        ROOT / "analysis" / "crash_frequency_soft_online" / "logs" / "f2_online_repartition_ohem.log",
        "crash_patchspectral_rescue_f2_online_repartition_ohem",
    ),
    (
        "crash_f1_dynamic8_soft_ohem",
        "soft-OHEM reference",
        ROOT / "analysis" / "crash_frequency_soft_online" / "logs" / "f1_dynamic8_soft_ohem.log",
        "crash_patchspectral_rescue_f1_dynamic8_soft_ohem",
    ),
    (
        "crash_previous_learnabledyn_fusion",
        "previous direct coauthor fusion + f2",
        ROOT / "analysis" / "copartner_sota_fusion" / "logs" / "crash_f2_learnabledyn_fusion.log",
        "crash_patchspectral_rescue_f2_online_repartition_ohem_learnabledyn_fusion",
    ),
]

TEST_RE = re.compile(r"^test (rel_err|mse|mae):([0-9eE+\-.]+)")
EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\b")


def safe_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def curve(path: Path):
    return np.asarray(np.load(path), dtype=float) if path.exists() else None


def parse_full_metrics(log: Path) -> dict[str, float]:
    groups: list[dict[str, float]] = []
    current: dict[str, float] | None = None
    epochs = []
    if not log.exists():
        return {
            "epochs_completed": 0,
            "sampled_rel_err": math.nan,
            "full_rel_err": math.nan,
            "full_mae": math.nan,
            "full_mse": math.nan,
        }
    for line in log.read_text(errors="ignore").splitlines():
        epoch_match = EPOCH_RE.match(line.strip())
        if epoch_match:
            epochs.append(int(epoch_match.group(1)))
        test_match = TEST_RE.match(line.strip())
        if not test_match:
            continue
        key, value = test_match.groups()
        if key == "rel_err":
            current = {"rel_err": safe_float(value), "mse": math.nan, "mae": math.nan}
            groups.append(current)
        elif current is not None:
            current[key] = safe_float(value)
    sampled = groups[0] if groups else {}
    full = groups[-1] if groups else {}
    return {
        "epochs_completed": max(epochs) + 1 if epochs else 0,
        "sampled_rel_err": sampled.get("rel_err", math.nan),
        "full_rel_err": full.get("rel_err", math.nan),
        "full_mae": full.get("mae", math.nan),
        "full_mse": full.get("mse", math.nan),
    }


def collect(name: str, note: str, log: Path, save_name: str) -> dict:
    train = curve(ROOT / "training_logs" / f"{save_name}_train_loss.npy")
    test = curve(ROOT / "training_logs" / f"{save_name}_test_loss.npy")
    parsed = parse_full_metrics(log)
    row = {
        "name": name,
        "note": note,
        "log": str(log.relative_to(ROOT)) if log.exists() else str(log),
        "curve_epochs": int(test.size) if test is not None else 0,
        "best_sampled_test": float(np.nanmin(test)) if test is not None and test.size else math.nan,
        "best_epoch": int(np.nanargmin(test)) if test is not None and test.size else -1,
        "final_sampled_test": float(test[-1]) if test is not None and test.size else math.nan,
        "final_train_objective": float(train[-1]) if train is not None and train.size else math.nan,
    }
    row.update(parsed)
    return row


def fmt(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.10g}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        collect(
            f"crash_copartner_patchspectral_tune_{suffix}",
            note,
            LOG_DIR / f"{suffix}.log",
            f"crash_copartner_patchspectral_tune_{suffix}",
        )
        for suffix, note in VARIANTS
    ]
    rows.extend(collect(name, note, log, save_name) for name, note, log, save_name in REFERENCES)
    rows = sorted(rows, key=lambda r: r["full_rel_err"] if not math.isnan(r["full_rel_err"]) else float("inf"))

    csv_path = OUT_DIR / "crash_copartner_patchspectral_tune_summary.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = OUT_DIR / "crash_copartner_patchspectral_tune_summary.md"
    lines = [
        "# Crash Copartner + PatchSpectral Tune",
        "",
        "Full-mesh metrics use the last `test rel_err/mse/mae` block in each log.",
        "",
        "| Rank | Name | Full Rel Err | MAE | MSE | Best Sampled | Note |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for idx, row in enumerate(rows, 1):
        lines.append(
            f"| {idx} | {row['name']} | {fmt(row['full_rel_err'])} | {fmt(row['full_mae'])} | "
            f"{fmt(row['full_mse'])} | {fmt(row['best_sampled_test'])} | {row['note']} |"
        )
    md_path.write_text("\n".join(lines) + "\n")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
