#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path


REPO_ROOT = Path("/home/panziyu/GeoPTv2/GeoPT")
OUT_DIR = REPO_ROOT / "analysis" / "copartner_sota_fusion"
LOG_DIR = OUT_DIR / "logs"


TEST_RE = re.compile(r"test (rel_err|mse|mae):([0-9eE+\-.]+)")
VAL_RE = re.compile(r"^rel_err:([0-9eE+\-.]+)")
EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\b")


BASELINES = {
    "aircraft": {
        "sota_name": "aircraft_l56_patchspectral",
        "log": REPO_ROOT / "analysis" / "aircraft_fusion_position_ablation_mixed" / "logs" / "l56.log",
        "fusion_name": "aircraft_l56_learnabledyn_fusion",
    },
    "dtchull": {
        "sota_name": "dtchull_l0_patchspectral",
        "log": REPO_ROOT / "analysis" / "dtchull_fusion_position_ablation" / "logs" / "l0.log",
        "fusion_name": "dtchull_l0_learnabledyn_fusion",
    },
    "nasa": {
        "sota_name": "nasa_l3_patchspectral",
        "log": REPO_ROOT / "analysis" / "nasa_fusion_position_ablation" / "logs" / "l3.log",
        "fusion_name": "nasa_l3_learnabledyn_fusion",
    },
    "crash": {
        "sota_name": "crash_f2_online_repartition_ohem",
        "log": REPO_ROOT / "analysis" / "crash_frequency_soft_online" / "logs" / "f2_online_repartition_ohem.log",
        "fusion_name": "crash_f2_learnabledyn_fusion",
    },
}


def safe_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def parse_log(path: Path) -> dict:
    result = {
        "log": str(path.relative_to(REPO_ROOT)) if path.exists() else str(path),
        "exists": path.exists(),
        "epochs_completed": 0,
        "final_val_rel_err": math.nan,
        "sampled_rel_err": math.nan,
        "sampled_mse": math.nan,
        "sampled_mae": math.nan,
        "full_rel_err": math.nan,
        "full_mse": math.nan,
        "full_mae": math.nan,
    }
    if not path.exists():
        return result

    groups: list[dict[str, float]] = []
    current: dict[str, float] | None = None
    final_val = math.nan
    max_epoch = -1
    for line in path.read_text(errors="ignore").splitlines():
        epoch_match = EPOCH_RE.search(line)
        if epoch_match:
            max_epoch = max(max_epoch, int(epoch_match.group(1)))
        val_match = VAL_RE.search(line)
        if val_match and not line.startswith("test "):
            final_val = safe_float(val_match.group(1))
        test_match = TEST_RE.search(line)
        if not test_match:
            continue
        key, value = test_match.groups()
        if key == "rel_err":
            current = {"rel_err": safe_float(value), "mse": math.nan, "mae": math.nan}
            groups.append(current)
        elif current is not None:
            current[key] = safe_float(value)

    result["epochs_completed"] = max_epoch + 1 if max_epoch >= 0 else 0
    result["final_val_rel_err"] = final_val
    if groups:
        sampled = groups[0]
        full = groups[-1]
        result["sampled_rel_err"] = sampled.get("rel_err", math.nan)
        result["sampled_mse"] = sampled.get("mse", math.nan)
        result["sampled_mae"] = sampled.get("mae", math.nan)
        result["full_rel_err"] = full.get("rel_err", math.nan)
        result["full_mse"] = full.get("mse", math.nan)
        result["full_mae"] = full.get("mae", math.nan)
    return result


def fmt(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.10g}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, info in BASELINES.items():
        base = parse_log(info["log"])
        fused = parse_log(LOG_DIR / f"{info['fusion_name']}.log")
        delta = fused["full_rel_err"] - base["full_rel_err"]
        rel_improvement = (
            (base["full_rel_err"] - fused["full_rel_err"]) / base["full_rel_err"]
            if base["full_rel_err"] and not math.isnan(base["full_rel_err"]) and not math.isnan(fused["full_rel_err"])
            else math.nan
        )
        rows.append(
            {
                "dataset": dataset,
                "baseline_name": info["sota_name"],
                "fusion_name": info["fusion_name"],
                "baseline_full_rel_err": base["full_rel_err"],
                "fusion_full_rel_err": fused["full_rel_err"],
                "delta_full_rel_err": delta,
                "relative_improvement": rel_improvement,
                "baseline_full_mae": base["full_mae"],
                "fusion_full_mae": fused["full_mae"],
                "baseline_full_mse": base["full_mse"],
                "fusion_full_mse": fused["full_mse"],
                "fusion_epochs_completed": fused["epochs_completed"],
                "fusion_final_val_rel_err": fused["final_val_rel_err"],
                "baseline_log": base["log"],
                "fusion_log": fused["log"],
            }
        )

    csv_path = OUT_DIR / "sota_prompt_fusion_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = OUT_DIR / "sota_prompt_fusion_summary.md"
    lines = [
        "# Copartner Local Dynamics Prompt + Existing SOTA",
        "",
        "Full mesh metrics use the last `test rel_err/mse/mae` block in each log.",
        "",
        "| Dataset | Baseline Rel | Fused Rel | Delta | Rel. Improve | Baseline MAE | Fused MAE | Baseline MSE | Fused MSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {dataset} | {brel} | {frel} | {delta} | {imp} | {bmae} | {fmae} | {bmse} | {fmse} |".format(
                dataset=row["dataset"],
                brel=fmt(row["baseline_full_rel_err"]),
                frel=fmt(row["fusion_full_rel_err"]),
                delta=fmt(row["delta_full_rel_err"]),
                imp=fmt(row["relative_improvement"]),
                bmae=fmt(row["baseline_full_mae"]),
                fmae=fmt(row["fusion_full_mae"]),
                bmse=fmt(row["baseline_full_mse"]),
                fmse=fmt(row["fusion_full_mse"]),
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- DrivAerML was not launched because `drivAerml_npys` inside the repo is empty.",
            "- The fusion setting enables `use_learnable_dynamics_prompt=1` and `use_learnable_prompt_fusion=1`; direction auxiliary loss is enabled for AirCraft and DTCHull.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
