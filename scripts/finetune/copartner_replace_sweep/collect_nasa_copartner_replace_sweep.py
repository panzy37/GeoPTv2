#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path


REPO_ROOT = Path("/home/panziyu/GeoPTv2/GeoPT")
OUT_DIR = REPO_ROOT / "analysis" / "copartner_replace_sweep" / "nasa"
LOG_DIR = OUT_DIR / "logs"
SOTA_LOG = REPO_ROOT / "analysis" / "nasa_fusion_position_ablation" / "logs" / "l3.log"
BASE_LOG = REPO_ROOT / "analysis" / "copartner_base_patchspectral" / "nasa" / "logs" / "nasa_copartner_replace.log"

TEST_RE = re.compile(r"test (rel_err|mse|mae):([0-9eE+\-.]+)")
VAL_RE = re.compile(r"^rel_err:([0-9eE+\-.]+)")
EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\b")


VARIANTS = [
    {
        "variant": "r0_lr3e4",
        "note": "lower lr 3e-4",
    },
    {
        "variant": "r1_lr7e4",
        "note": "higher lr 7e-4",
    },
    {
        "variant": "r2_hidden32",
        "note": "smaller learnable prompt hidden 32",
    },
    {
        "variant": "r3_hidden128",
        "note": "larger learnable prompt hidden 128",
    },
    {
        "variant": "r4_backbone_lr05",
        "note": "backbone lr scale 0.5",
    },
    {
        "variant": "r5_wd5e5",
        "note": "larger weight decay 5e-5",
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
    base = parse_log(BASE_LOG)

    rows = []
    base_row = {
        "variant": "base_nasa_copartner_replace",
        "note": "previous copartner replace base",
        "sota_full_rel_err": sota["full_rel_err"],
        "base_full_rel_err": base["full_rel_err"],
        "variant_full_rel_err": base["full_rel_err"],
        "delta_vs_sota": delta(base["full_rel_err"], sota["full_rel_err"]),
        "relative_improvement_vs_sota": improvement(base["full_rel_err"], sota["full_rel_err"]),
        "delta_vs_base": 0.0,
        "relative_improvement_vs_base": 0.0,
        "sota_full_mae": sota["full_mae"],
        "base_full_mae": base["full_mae"],
        "variant_full_mae": base["full_mae"],
        "sota_full_mse": sota["full_mse"],
        "base_full_mse": base["full_mse"],
        "variant_full_mse": base["full_mse"],
        "epochs_completed": base["epochs_completed"],
        "final_val_rel_err": base["final_val_rel_err"],
        "log": base["log"],
    }
    rows.append(base_row)

    for spec in VARIANTS:
        result = parse_log(LOG_DIR / f"{spec['variant']}.log")
        rows.append(
            {
                **spec,
                "sota_full_rel_err": sota["full_rel_err"],
                "base_full_rel_err": base["full_rel_err"],
                "variant_full_rel_err": result["full_rel_err"],
                "delta_vs_sota": delta(result["full_rel_err"], sota["full_rel_err"]),
                "relative_improvement_vs_sota": improvement(result["full_rel_err"], sota["full_rel_err"]),
                "delta_vs_base": delta(result["full_rel_err"], base["full_rel_err"]),
                "relative_improvement_vs_base": improvement(result["full_rel_err"], base["full_rel_err"]),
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
        )

    csv_path = OUT_DIR / "nasa_copartner_replace_sweep_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ranked = sorted(
        [row for row in rows if not math.isnan(row["variant_full_rel_err"])],
        key=lambda row: row["variant_full_rel_err"],
    )

    md_path = OUT_DIR / "nasa_copartner_replace_sweep_summary.md"
    lines = [
        "# NASA Copartner Replace Sweep",
        "",
        f"SOTA full mesh rel err: `{fmt(sota['full_rel_err'])}`, "
        f"MAE: `{fmt(sota['full_mae'])}`, MSE: `{fmt(sota['full_mse'])}`.",
        f"Previous copartner replace base rel err: `{fmt(base['full_rel_err'])}`.",
        "",
        "| Rank | Variant | Rel Err | vs Base | Improve vs Base | vs SOTA | MAE | MSE | Note |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            "| {rank} | {variant} | {rel} | {d_base} | {i_base} | {d_sota} | {mae} | {mse} | {note} |".format(
                rank=rank,
                variant=row["variant"],
                rel=fmt(row["variant_full_rel_err"]),
                d_base=fmt(row["delta_vs_base"]),
                i_base=fmt(row["relative_improvement_vs_base"]),
                d_sota=fmt(row["delta_vs_sota"]),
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

