#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np


VARIANTS = [
    ("l1", "1", "nasa_geopt_8layers_patchspectral_adapterbasic_hidden_fusion_l1", "logs/l1.log"),
    ("l3", "3", "nasa_geopt_8layers_patchspectral_adapterbasic_hidden_fusion_l3", "logs/l3.log"),
    ("l5", "5", "nasa_geopt_8layers_patchspectral_adapterbasic_hidden_fusion_l5", "logs/l5.log"),
    ("l6_existing", "6", "nasa_geopt_8layers_patchspectral_adapterbasic_hidden_l6", None),
    ("l13", "1,3", "nasa_geopt_8layers_patchspectral_adapterbasic_hidden_fusion_l13", "logs/l13.log"),
    ("l35", "3,5", "nasa_geopt_8layers_patchspectral_adapterbasic_hidden_fusion_l35", "logs/l35.log"),
    ("l46", "4,6", "nasa_geopt_8layers_patchspectral_adapterbasic_hidden_fusion_l46", "logs/l46.log"),
    ("l56", "5,6", "nasa_geopt_8layers_patchspectral_adapterbasic_hidden_fusion_l56", "logs/l56.log"),
]


def _load_curve(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.asarray(np.load(path), dtype=float)


def _parse_test_rel_err(log_path: Path | None) -> tuple[float, float]:
    if log_path is None or not log_path.exists():
        return math.nan, math.nan
    values = []
    pattern = re.compile(r"^test rel_err:(.+)$")
    for line in log_path.read_text(errors="ignore").splitlines():
        match = pattern.match(line.strip())
        if match:
            try:
                values.append(float(match.group(1)))
            except ValueError:
                pass
    if len(values) >= 2:
        return values[-2], values[-1]
    if len(values) == 1:
        return values[-1], math.nan
    return math.nan, math.nan


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    out_dir = repo_root / "analysis" / "nasa_fusion_position_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for variant, layers, save_name, rel_log in VARIANTS:
        train_curve = _load_curve(repo_root / "training_logs" / f"{save_name}_train_loss.npy")
        test_curve = _load_curve(repo_root / "training_logs" / f"{save_name}_test_loss.npy")
        log_path = out_dir / rel_log if rel_log else None
        sampled_rel_err, full_mesh_rel_err = _parse_test_rel_err(log_path)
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
