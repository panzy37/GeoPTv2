#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path


REPO_ROOT = Path("/home/panziyu/GeoPTv2/GeoPT")
OUT_DIR = REPO_ROOT / "analysis" / "nasa_learnable_spectral_prompt"
LOG_DIR = OUT_DIR / "logs"
BASELINE_LOG = REPO_ROOT / "analysis" / "nasa_fusion_position_ablation" / "logs" / "l3.log"

TEST_RE = re.compile(r"test (rel_err|mse|mae):([0-9eE+\-.]+)")
VAL_RE = re.compile(r"^rel_err:([0-9eE+\-.]+)")
EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\b")

VARIANTS = [
    {
        "variant": "a_manual_backbone_learnable_detached_spectral",
        "backbone_prompt_source": "manual",
        "patch_spectral_prompt_source": "learnable_detached",
    },
    {
        "variant": "b_manual_backbone_learnable_spectral",
        "backbone_prompt_source": "manual",
        "patch_spectral_prompt_source": "learnable",
    },
    {
        "variant": "c_learnable_backbone_learnable_spectral_parallel",
        "backbone_prompt_source": "learnable",
        "patch_spectral_prompt_source": "learnable",
    },
]


def parse_log(path: Path) -> dict:
    out = {
        "exists": path.exists(),
        "epochs_completed": 0,
        "final_val_rel_err": math.nan,
        "full_rel_err": math.nan,
        "full_mse": math.nan,
        "full_mae": math.nan,
        "log": str(path.relative_to(REPO_ROOT)) if path.exists() else str(path),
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
            out["final_val_rel_err"] = float(val_match.group(1))
        test_match = TEST_RE.search(line)
        if not test_match:
            continue
        key, value = test_match.groups()
        if key == "rel_err":
            current = {"rel_err": float(value), "mse": math.nan, "mae": math.nan}
            groups.append(current)
        elif current is not None:
            current[key] = float(value)
    out["epochs_completed"] = max_epoch + 1 if max_epoch >= 0 else 0
    if groups:
        full = groups[-1]
        out["full_rel_err"] = full.get("rel_err", math.nan)
        out["full_mse"] = full.get("mse", math.nan)
        out["full_mae"] = full.get("mae", math.nan)
    return out


def fmt(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.10g}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline = parse_log(BASELINE_LOG)
    rows = []
    for spec in VARIANTS:
        result = parse_log(LOG_DIR / f"{spec['variant']}.log")
        delta = result["full_rel_err"] - baseline["full_rel_err"]
        rel_improvement = (
            (baseline["full_rel_err"] - result["full_rel_err"]) / baseline["full_rel_err"]
            if not math.isnan(baseline["full_rel_err"]) and not math.isnan(result["full_rel_err"])
            else math.nan
        )
        rows.append(
            {
                **spec,
                "baseline_full_rel_err": baseline["full_rel_err"],
                "variant_full_rel_err": result["full_rel_err"],
                "delta_full_rel_err": delta,
                "relative_improvement": rel_improvement,
                "baseline_full_mae": baseline["full_mae"],
                "variant_full_mae": result["full_mae"],
                "baseline_full_mse": baseline["full_mse"],
                "variant_full_mse": result["full_mse"],
                "epochs_completed": result["epochs_completed"],
                "final_val_rel_err": result["final_val_rel_err"],
                "log": result["log"],
            }
        )

    csv_path = OUT_DIR / "nasa_learnable_spectral_prompt_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = OUT_DIR / "nasa_learnable_spectral_prompt_summary.md"
    lines = [
        "# NASA Learnable Spectral Prompt Ablation",
        "",
        "Baseline is NASA PatchSpectral l3: backbone prompt = manual, PatchSpectral prompt = backbone/manual.",
        "",
        "| Variant | Backbone Prompt | PatchSpectral Prompt | Rel Err | Delta | Rel. Improve | MAE | MSE |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {variant} | {backbone} | {patch} | {rel} | {delta} | {imp} | {mae} | {mse} |".format(
                variant=row["variant"],
                backbone=row["backbone_prompt_source"],
                patch=row["patch_spectral_prompt_source"],
                rel=fmt(row["variant_full_rel_err"]),
                delta=fmt(row["delta_full_rel_err"]),
                imp=fmt(row["relative_improvement"]),
                mae=fmt(row["variant_full_mae"]),
                mse=fmt(row["variant_full_mse"]),
            )
        )
    lines.extend(
        [
            "",
            f"Baseline full mesh rel err: `{fmt(baseline['full_rel_err'])}`, MAE: `{fmt(baseline['full_mae'])}`, MSE: `{fmt(baseline['full_mse'])}`.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
