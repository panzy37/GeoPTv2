#!/usr/bin/env python
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np


VARIANTS = [
    ("a0_plain_outres_l4_lr1e3", "plain + output_residual + l4 + lr1e-3"),
    ("a1_plain_outres_l4_impact_lr1e3", "a0 + impact_hybrid prompt"),
    ("a2_adapter_outres_l4_impact_lr1e3", "a1 + compact_enhanced adapter"),
    ("a3_adapter_outres_l4_impact_angle_lr1e3", "a2 + angle head"),
]

REFERENCES = [
    ("crash_geopt_transolver_new_data", "plain baseline"),
    ("crash_geopt_transolver_adapter", "adapter baseline"),
    ("crash_geopt_transolver_adapter_anglehead", "adapter + angle head"),
    ("crash_geopt_transolver_adapter_rff_spectral_joint", "adapter + rff spectral joint"),
    ("crash_geopt_8layers_patchspectral_gated", "original patchspectral gated"),
]


def _load_curve(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.asarray(np.load(path), dtype=float)


def _curve_stats(name: str, note: str, root: Path) -> dict[str, object]:
    test_curve = _load_curve(root / f"{name}_test_loss.npy")
    train_curve = _load_curve(root / f"{name}_train_loss.npy")
    if test_curve is None or train_curve is None:
        return {
            "name": name,
            "note": note,
            "epochs_completed": 0,
            "best_test": math.nan,
            "best_epoch": -1,
            "final_test": math.nan,
            "final_train": math.nan,
            "checkpoint_exists": False,
        }
    finite = np.isfinite(test_curve)
    if not finite.any():
        best_test = math.nan
        best_epoch = -1
    else:
        best_epoch = int(np.nanargmin(test_curve))
        best_test = float(np.nanmin(test_curve))
    return {
        "name": name,
        "note": note,
        "epochs_completed": int(test_curve.size),
        "best_test": best_test,
        "best_epoch": best_epoch,
        "final_test": float(test_curve[-1]),
        "final_train": float(train_curve[-1]),
        "checkpoint_exists": (root.parent / "checkpoints" / f"{name}.pt").exists(),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    log_root = repo_root / "training_logs"
    out_dir = repo_root / "analysis" / "crash_patchspectral_rescue"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for suffix, note in VARIANTS:
        rows.append(_curve_stats(f"crash_patchspectral_rescue_{suffix}", note, log_root))
    for name, note in REFERENCES:
        rows.append(_curve_stats(name, note, log_root))

    out_csv = out_dir / "crash_patchspectral_rescue_summary.csv"
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(out_csv)


if __name__ == "__main__":
    main()
