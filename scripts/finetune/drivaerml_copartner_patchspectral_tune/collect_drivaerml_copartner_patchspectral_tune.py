#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
import re
from pathlib import Path


REPO_ROOT = Path("/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT")
DATA_LOG_DIR = Path("/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data/logs")
OUT_DIR = REPO_ROOT / "analysis" / "drivaerml_copartner_patchspectral_tune"
LOG_DIR = OUT_DIR / "logs"

TEST_RE = re.compile(r"test (rel_err|mse|mae):([0-9eE+\-.]+)")
VAL_RE = re.compile(r"^rel_err:([0-9eE+\-.]+)")
EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\b")

REFERENCE_LOGS = [
    (
        "standalone_patchspectral",
        "reference: pure DrivAerML PatchSpectral",
        DATA_LOG_DIR / "train_drivaerml_patchspectral_20260521_145915.log",
    ),
    (
        "standalone_patchspectral_pressure_c1",
        "reference: pressure-safe PatchSpectral c1",
        DATA_LOG_DIR / "train_drivAerml_patchspectral_pressure_c1_affine_tiny_20260527_222316.log",
    ),
]

VARIANTS = [
    ("p1_patchspectral_fusion_h64_dir0", "coauthor fusion + pure PatchSpectral, hidden64, no direction aux"),
    ("p2_patchspectral_fusion_h64_dir1", "coauthor fusion + pure PatchSpectral, hidden64, direction aux"),
    ("c1_pressure_fusion_h64_dir0", "coauthor fusion + pressure-safe PatchSpectral c1, hidden64, no direction aux"),
    ("c2_pressure_fusion_h64_dir1", "coauthor fusion + pressure-safe PatchSpectral c1, hidden64, direction aux"),
]


def safe_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def parse_log(path: Path) -> dict:
    out = {
        "log": str(path),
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


def fmt(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.10g}"


def delta(value: float, ref: float) -> float:
    if math.isnan(value) or math.isnan(ref):
        return math.nan
    return value - ref


def improvement(value: float, ref: float) -> float:
    if math.isnan(value) or math.isnan(ref) or ref == 0:
        return math.nan
    return (ref - value) / ref


def make_row(name: str, note: str, result: dict, pure_ref: dict, pressure_ref: dict) -> dict:
    ref = pressure_ref if name.startswith("c") or "pressure" in name else pure_ref
    return {
        "variant": name,
        "note": note,
        "reference": "pressure_c1" if ref is pressure_ref else "pure_patchspectral",
        "reference_full_rel_err": ref["full_rel_err"],
        "variant_full_rel_err": result["full_rel_err"],
        "delta_vs_reference": delta(result["full_rel_err"], ref["full_rel_err"]),
        "relative_improvement_vs_reference": improvement(result["full_rel_err"], ref["full_rel_err"]),
        "reference_full_mae": ref["full_mae"],
        "variant_full_mae": result["full_mae"],
        "reference_full_mse": ref["full_mse"],
        "variant_full_mse": result["full_mse"],
        "epochs_completed": result["epochs_completed"],
        "final_val_rel_err": result["final_val_rel_err"],
        "log": result["log"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    refs = [(name, note, parse_log(path)) for name, note, path in REFERENCE_LOGS]
    pure_ref = refs[0][2]
    pressure_ref = refs[1][2]

    rows = []
    for name, note, parsed in refs:
        rows.append(make_row(name, note, parsed, pure_ref, pressure_ref))
    for variant, note in VARIANTS:
        rows.append(make_row(variant, note, parse_log(LOG_DIR / f"{variant}.log"), pure_ref, pressure_ref))

    csv_path = OUT_DIR / "drivaerml_copartner_patchspectral_tune_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ranked = sorted(
        [row for row in rows if not math.isnan(row["variant_full_rel_err"])],
        key=lambda row: row["variant_full_rel_err"],
    )
    md_path = OUT_DIR / "drivaerml_copartner_patchspectral_tune_summary.md"
    lines = [
        "# DrivAerML Copartner + PatchSpectral Tune",
        "",
        f"Pure PatchSpectral reference full rel err: `{fmt(pure_ref['full_rel_err'])}`, "
        f"MAE: `{fmt(pure_ref['full_mae'])}`, MSE: `{fmt(pure_ref['full_mse'])}`.",
        f"Pressure-safe PatchSpectral c1 reference full rel err: `{fmt(pressure_ref['full_rel_err'])}`, "
        f"MAE: `{fmt(pressure_ref['full_mae'])}`, MSE: `{fmt(pressure_ref['full_mse'])}`.",
        "",
        "| Rank | Variant | Reference | Rel Err | vs Ref | Improve vs Ref | MAE | MSE | Note |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            "| {rank} | {variant} | {ref} | {rel} | {delta_ref} | {imp_ref} | {mae} | {mse} | {note} |".format(
                rank=rank,
                variant=row["variant"],
                ref=row["reference"],
                rel=fmt(row["variant_full_rel_err"]),
                delta_ref=fmt(row["delta_vs_reference"]),
                imp_ref=fmt(row["relative_improvement_vs_reference"]),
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
