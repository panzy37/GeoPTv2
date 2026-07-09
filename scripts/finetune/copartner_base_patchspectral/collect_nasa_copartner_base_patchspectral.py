#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path


REPO_ROOT = Path("/home/panziyu/GeoPTv2/GeoPT")
OUT_DIR = REPO_ROOT / "analysis" / "copartner_base_patchspectral" / "nasa"
LOG_DIR = OUT_DIR / "logs"
SOTA_LOG = REPO_ROOT / "analysis" / "nasa_fusion_position_ablation" / "logs" / "l3.log"

TEST_RE = re.compile(r"test (rel_err|mse|mae):([0-9eE+\-.]+)")
VAL_RE = re.compile(r"^rel_err:([0-9eE+\-.]+)")
EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\b")


VARIANTS = [
    {
        "variant": "nasa_copartner_replace",
        "base_family": "replace",
        "patch_spectral": 0,
        "note": "learnable dynamics prompt replaces manual prompt",
    },
    {
        "variant": "nasa_copartner_replace_patchspectral",
        "base_family": "replace",
        "patch_spectral": 1,
        "note": "PatchSpectral on top of learnable prompt replacement",
    },
    {
        "variant": "nasa_copartner_fusion",
        "base_family": "fusion",
        "patch_spectral": 0,
        "note": "manual and learnable dynamics prompts are fused",
    },
    {
        "variant": "nasa_copartner_fusion_patchspectral",
        "base_family": "fusion",
        "patch_spectral": 1,
        "note": "PatchSpectral on top of fused copartner prompt",
    },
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
        "sampled_rel_err": math.nan,
        "sampled_mse": math.nan,
        "sampled_mae": math.nan,
        "full_rel_err": math.nan,
        "full_mse": math.nan,
        "full_mae": math.nan,
    }
    if not path.exists():
        return out

    groups: list[dict[str, float]] = []
    current: dict[str, float] | None = None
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
        sampled = groups[0]
        full = groups[-1]
        out["sampled_rel_err"] = sampled.get("rel_err", math.nan)
        out["sampled_mse"] = sampled.get("mse", math.nan)
        out["sampled_mae"] = sampled.get("mae", math.nan)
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sota = parse_log(SOTA_LOG)

    parsed = {}
    for spec in VARIANTS:
        parsed[spec["variant"]] = parse_log(LOG_DIR / f"{spec['variant']}.log")

    base_by_family = {
        "replace": parsed["nasa_copartner_replace"],
        "fusion": parsed["nasa_copartner_fusion"],
    }

    rows = []
    for spec in VARIANTS:
        result = parsed[spec["variant"]]
        family_base = base_by_family[spec["base_family"]]
        rows.append(
            {
                **spec,
                "sota_full_rel_err": sota["full_rel_err"],
                "variant_full_rel_err": result["full_rel_err"],
                "delta_vs_sota": delta(result["full_rel_err"], sota["full_rel_err"]),
                "relative_improvement_vs_sota": improvement(result["full_rel_err"], sota["full_rel_err"]),
                "base_full_rel_err": family_base["full_rel_err"],
                "delta_vs_copartner_base": delta(result["full_rel_err"], family_base["full_rel_err"]),
                "relative_improvement_vs_copartner_base": improvement(
                    result["full_rel_err"], family_base["full_rel_err"]
                ),
                "sota_full_mae": sota["full_mae"],
                "variant_full_mae": result["full_mae"],
                "base_full_mae": family_base["full_mae"],
                "sota_full_mse": sota["full_mse"],
                "variant_full_mse": result["full_mse"],
                "base_full_mse": family_base["full_mse"],
                "epochs_completed": result["epochs_completed"],
                "final_val_rel_err": result["final_val_rel_err"],
                "log": result["log"],
            }
        )

    csv_path = OUT_DIR / "nasa_copartner_base_patchspectral_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = OUT_DIR / "nasa_copartner_base_patchspectral_summary.md"
    lines = [
        "# NASA Copartner Base + PatchSpectral",
        "",
        "The SOTA reference is NASA PatchSpectral l3. The copartner base reference is family-specific: "
        "`replace` compares against `nasa_copartner_replace`, and `fusion` compares against "
        "`nasa_copartner_fusion`.",
        "",
        "| Variant | Family | PS | Rel Err | vs Copartner Base | Improve vs Base | vs SOTA | MAE | MSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {variant} | {family} | {ps} | {rel} | {d_base} | {i_base} | {d_sota} | {mae} | {mse} |".format(
                variant=row["variant"],
                family=row["base_family"],
                ps=row["patch_spectral"],
                rel=fmt(row["variant_full_rel_err"]),
                d_base=fmt(row["delta_vs_copartner_base"]),
                i_base=fmt(row["relative_improvement_vs_copartner_base"]),
                d_sota=fmt(row["delta_vs_sota"]),
                mae=fmt(row["variant_full_mae"]),
                mse=fmt(row["variant_full_mse"]),
            )
        )
    lines.extend(
        [
            "",
            f"SOTA full mesh rel err: `{fmt(sota['full_rel_err'])}`, "
            f"MAE: `{fmt(sota['full_mae'])}`, MSE: `{fmt(sota['full_mse'])}`.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()

