#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np


VARIANTS = [
    ("l0", "0"),
    ("l1", "1"),
    ("l2", "2"),
    ("l3", "3"),
    ("l4", "4"),
    ("l5", "5"),
    ("l6", "6"),
    ("l13", "1,3"),
    ("l12", "1,2"),
    ("l23", "2,3"),
    ("l24", "2,4"),
    ("l34", "3,4"),
    ("l35", "3,5"),
    ("l45", "4,5"),
    ("l46", "4,6"),
    ("l56", "5,6"),
    ("l135", "1,3,5"),
]


def _safe_float(value: str) -> float:
    try:
        return float(value.strip())
    except ValueError:
        return math.nan


def _load_curve(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.asarray(np.load(path), dtype=float)


def _parse_final_tests(log_path: Path) -> tuple[float, float]:
    if not log_path.exists():
        return math.nan, math.nan
    values = []
    pattern = re.compile(r"^test rel_err:(.+)$")
    for line in log_path.read_text(errors="ignore").splitlines():
        match = pattern.match(line.strip())
        if match:
            values.append(_safe_float(match.group(1)))
    if len(values) >= 2:
        return values[-2], values[-1]
    if len(values) == 1:
        return values[-1], math.nan
    return math.nan, math.nan


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    out_dir = repo_root / "analysis" / "aircraft_fusion_position_ablation"
    log_dirs = [
        out_dir / "logs",
        repo_root / "analysis" / "aircraft_fusion_position_ablation_odd" / "logs",
        repo_root / "analysis" / "aircraft_fusion_position_ablation_mixed" / "logs",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for variant, layers in VARIANTS:
        save_name = f"craft_geopt_8layers_surface_patchspectral_gated_fusion_{variant}"
        train_curve = _load_curve(repo_root / "training_logs" / f"{save_name}_train_loss.npy")
        test_curve = _load_curve(repo_root / "training_logs" / f"{save_name}_test_loss.npy")
        log_path = next((path / f"{variant}.log" for path in log_dirs if (path / f"{variant}.log").exists()), log_dirs[0] / f"{variant}.log")
        sampled_rel_err, full_mesh_rel_err = _parse_final_tests(log_path)

        if test_curve is not None and test_curve.size:
            best_epoch = int(np.nanargmin(test_curve))
            best_val_rel_err = float(np.nanmin(test_curve))
            final_val_rel_err = float(test_curve[-1])
            epochs_completed = int(test_curve.size)
        else:
            best_epoch = -1
            best_val_rel_err = math.nan
            final_val_rel_err = math.nan
            epochs_completed = 0

        rows.append(
            {
                "variant": variant,
                "patch_spectral_layers": layers,
                "save_name": save_name,
                "epochs_completed": epochs_completed,
                "best_epoch": best_epoch,
                "best_val_rel_err": best_val_rel_err,
                "final_val_rel_err": final_val_rel_err,
                "final_sampled_test_rel_err": sampled_rel_err,
                "final_full_mesh_test_rel_err": full_mesh_rel_err,
                "final_train_loss": float(train_curve[-1]) if train_curve is not None and train_curve.size else math.nan,
                "checkpoint_exists": (repo_root / "checkpoints" / f"{save_name}.pt").exists(),
            }
        )

    out_csv = out_dir / "fusion_position_ablation_summary.csv"
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(out_csv)


if __name__ == "__main__":
    main()
