#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path


REPO_ROOT = Path("/home/panziyu/GeoPTv2/GeoPT")
OUT_DIR = REPO_ROOT / "analysis" / "copartner_replace_refine2" / "nasa"
LOG_DIR = OUT_DIR / "logs"
SOTA_LOG = REPO_ROOT / "analysis" / "nasa_fusion_position_ablation" / "logs" / "l3.log"
BASE_LOG = REPO_ROOT / "analysis" / "copartner_replace_refine" / "nasa" / "logs" / "q1_h128_lr55e4.log"

TEST_RE = re.compile(r"test (rel_err|mse|mae):([0-9eE+\-.]+)")
VAL_RE = re.compile(r"^rel_err:([0-9eE+\-.]+)")
EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\b")

VARIANTS = [
    ("t0_h128_lr52e4", "hidden128 lr 5.2e-4"),
    ("t1_h128_lr58e4", "hidden128 lr 5.8e-4"),
    ("t2_h128_lr60e4", "hidden128 lr 6.0e-4"),
    ("t3_h96_lr55e4", "hidden96 lr 5.5e-4"),
    ("t4_h160_lr55e4", "hidden160 lr 5.5e-4"),
    ("t5_h128_lr55e4_wd5e5", "hidden128 lr 5.5e-4 weight decay 5e-5"),
    ("t6_h128_lr55e4_pct02", "hidden128 lr 5.5e-4 pct_start 0.2"),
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


def row(variant: str, note: str, result: dict, base: dict, sota: dict) -> dict:
    return {
        "variant": variant,
        "note": note,
        "sota_full_rel_err": sota["full_rel_err"],
        "base_full_rel_err": base["full_rel_err"],
        "variant_full_rel_err": result["full_rel_err"],
        "delta_vs_sota": delta(result["full_rel_err"], sota["full_rel_err"]),
        "relative_improvement_vs_sota": improvement(result["full_rel_err"], sota["full_rel_err"]),
        "delta_vs_q1_base": delta(result["full_rel_err"], base["full_rel_err"]),
        "relative_improvement_vs_q1_base": improvement(result["full_rel_err"], base["full_rel_err"]),
        "sota_full_mae": sota["full_mae"],
        "base_full_mae": base["full_mae"],
        "variant_full_mae": result["full_mae"],
        "sota_full_mse": sota["full_mse"],
        "base_full_mse": base["full_mse"],
        "variant_full_mse": result["full_mse"],
        "epochs_completed": result["epochs_completed"],
        "final_val_rel_err": result["final_val_rel_err"],
        "log": result["log"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sota = parse_log(SOTA_LOG)
    base = parse_log(BASE_LOG)

    rows = [row("base_q1_h128_lr55e4", "previous best q1", base, base, sota)]
    for variant, note in VARIANTS:
        rows.append(row(variant, note, parse_log(LOG_DIR / f"{variant}.log"), base, sota))

    csv_path = OUT_DIR / "nasa_copartner_replace_refine2_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ranked = sorted(
        [item for item in rows if not math.isnan(item["variant_full_rel_err"])],
        key=lambda item: item["variant_full_rel_err"],
    )
    md_path = OUT_DIR / "nasa_copartner_replace_refine2_summary.md"
    lines = [
        "# NASA Copartner Replace Refine 2",
        "",
        f"SOTA full mesh rel err: `{fmt(sota['full_rel_err'])}`, "
        f"MAE: `{fmt(sota['full_mae'])}`, MSE: `{fmt(sota['full_mse'])}`.",
        f"Q1 base rel err: `{fmt(base['full_rel_err'])}`.",
        "",
        "| Rank | Variant | Rel Err | vs Q1 Base | Improve vs Q1 | vs SOTA | MAE | MSE | Note |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, item in enumerate(ranked, start=1):
        lines.append(
            "| {rank} | {variant} | {rel} | {d_base} | {i_base} | {d_sota} | {mae} | {mse} | {note} |".format(
                rank=rank,
                variant=item["variant"],
                rel=fmt(item["variant_full_rel_err"]),
                d_base=fmt(item["delta_vs_q1_base"]),
                i_base=fmt(item["relative_improvement_vs_q1_base"]),
                d_sota=fmt(item["delta_vs_sota"]),
                mae=fmt(item["variant_full_mae"]),
                mse=fmt(item["variant_full_mse"]),
                note=item["note"],
            )
        )
    md_path.write_text("\n".join(lines) + "\n")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()

