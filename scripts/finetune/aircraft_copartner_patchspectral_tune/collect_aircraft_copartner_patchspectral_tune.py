#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path


REPO_ROOT = Path("/home/panziyu/GeoPTv2/GeoPT")
OUT_DIR = REPO_ROOT / "analysis" / "aircraft_copartner_patchspectral_tune"
LOG_DIR = OUT_DIR / "logs"
STANDALONE_LOG = REPO_ROOT / "analysis" / "aircraft_fusion_position_ablation_mixed" / "logs" / "l56.log"
PREVIOUS_COMBO_LOG = REPO_ROOT / "analysis" / "copartner_sota_fusion" / "logs" / "aircraft_l56_learnabledyn_fusion.log"

TEST_RE = re.compile(r"test (rel_err|mse|mae):([0-9eE+\-.]+)")
VAL_RE = re.compile(r"^rel_err:([0-9eE+\-.]+)")
EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\b")

VARIANTS = [
    ("a1_fusion_h128_l56_dir1", "fusion backbone, hidden128, patch prompt=fused, direction aux"),
    ("a2_fusion_h64_l56_dir0", "fusion backbone, hidden64, patch prompt=fused, no direction aux"),
    ("a3_fusion_h64_l56_patchmanual_dir1", "fusion backbone, hidden64, patch prompt=manual, direction aux"),
    ("a4_fusion_h128_l56_patchmanual_dir1", "fusion backbone, hidden128, patch prompt=manual, direction aux"),
    ("a5_replace_h128_l56_patchmanual_dir1", "learnable replacement backbone, hidden128, patch prompt=manual, direction aux"),
    ("a6_replace_h128_l56_patchlearnable_dir1", "learnable replacement backbone, hidden128, patch prompt=learnable, direction aux"),
    ("a7_fusion_h64_l46_patchmanual_dir1", "fusion backbone, hidden64, layers 4,6, patch prompt=manual, direction aux"),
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
        "full_rel_err": math.nan,
        "full_mse": math.nan,
        "full_mae": math.nan,
    }
    if not path.exists():
        return out

    groups = []
    current = None
    max_epoch = -1
    for line in path.read_text(errors="ignore").splitlines():
        epoch_match = EPOCH_RE.search(line)
        if epoch_match:
            max_epoch = max(max_epoch, int(epoch_match.group(1)))
        val_match = VAL_RE.search(line)
        if val_match and not line.startswith("test "):
            out["final_val_rel_err"] = safe_float(val_match.group(1))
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
    if groups:
        full = groups[-1]
        out["full_rel_err"] = full.get("rel_err", math.nan)
        out["full_mse"] = full.get("mse", math.nan)
        out["full_mae"] = full.get("mae", math.nan)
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
        "final_val_rel_err": result["final_val_rel_err"],
        "log": result["log"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    standalone = parse_log(STANDALONE_LOG)
    previous_combo = parse_log(PREVIOUS_COMBO_LOG)

    rows = [
        make_row(
            "standalone_patchspectral_l56",
            "reference: standalone AirCraft PatchSpectral l56",
            standalone,
            standalone,
            previous_combo,
        ),
        make_row(
            "previous_aircraft_l56_learnabledyn_fusion",
            "reference: previous direct copartner fusion + PatchSpectral",
            previous_combo,
            standalone,
            previous_combo,
        ),
    ]
    for variant, note in VARIANTS:
        rows.append(make_row(variant, note, parse_log(LOG_DIR / f"{variant}.log"), standalone, previous_combo))

    csv_path = OUT_DIR / "aircraft_copartner_patchspectral_tune_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ranked = sorted(
        [row for row in rows if not math.isnan(row["variant_full_rel_err"])],
        key=lambda row: row["variant_full_rel_err"],
    )
    md_path = OUT_DIR / "aircraft_copartner_patchspectral_tune_summary.md"
    lines = [
        "# AirCraft Copartner + PatchSpectral Tune",
        "",
        f"Standalone PatchSpectral l56 full mesh rel err: `{fmt(standalone['full_rel_err'])}`, "
        f"MAE: `{fmt(standalone['full_mae'])}`, MSE: `{fmt(standalone['full_mse'])}`.",
        f"Previous direct copartner fusion + PatchSpectral rel err: `{fmt(previous_combo['full_rel_err'])}`.",
        "",
        "| Rank | Variant | Rel Err | vs Standalone | Improve vs Standalone | vs Previous Combo | MAE | MSE | Note |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            "| {rank} | {variant} | {rel} | {d_standalone} | {i_standalone} | {d_combo} | {mae} | {mse} | {note} |".format(
                rank=rank,
                variant=row["variant"],
                rel=fmt(row["variant_full_rel_err"]),
                d_standalone=fmt(row["delta_vs_standalone"]),
                i_standalone=fmt(row["relative_improvement_vs_standalone"]),
                d_combo=fmt(row["delta_vs_previous_combo"]),
                mae=fmt(row["variant_full_mae"]),
                mse=fmt(row["variant_full_mse"]),
                note=row["note"],
            )
        )
    md_path.write_text("\n".join(lines) + "\n")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()

