#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np


VARIANTS = [
    ("k0_b4_aux_only", "train-only intermediate auxiliary head; discarded at evaluation"),
    ("k1_b4_explicit_residual", "zero-init label base plus backbone residual"),
    ("k2_b4_smooth_base_residual", "KNN-smoothed base plus explicitly supervised hotspot residual"),
    ("k3_b4_smooth_base_gated_residual", "smoothed base plus zero-init gated hotspot residual"),
]

REFERENCES = [
    ("crash_patchspectral_rescue_b4_a1_k32_c8192_topk8", "current b4 best"),
    ("crash_patchspectral_rescue_j1_b4_base_k4_nodetach", "previous direct-add base result"),
]

FULL_MESH_PATTERN = re.compile(r"^test rel_err:(.+)$")


def load_curve(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.asarray(np.load(path), dtype=float)


def extract_full_mesh(log_path: Path) -> float:
    if not log_path.exists():
        return math.nan
    values = []
    for line in log_path.read_text(errors="ignore").splitlines():
        match = FULL_MESH_PATTERN.match(line.strip())
        if match:
            try:
                values.append(float(match.group(1)))
            except ValueError:
                pass
    return values[-1] if values else math.nan


def collect_row(name: str, note: str, repo_root: Path, log_path: Path) -> dict[str, object]:
    log_root = repo_root / "training_logs"
    test_curve = load_curve(log_root / f"{name}_test_loss.npy")
    train_curve = load_curve(log_root / f"{name}_train_loss.npy")
    if test_curve is None or train_curve is None:
        return {
            "name": name,
            "note": note,
            "epochs_completed": 0,
            "best_sampled_test": math.nan,
            "best_epoch": -1,
            "final_sampled_test": math.nan,
            "final_train_objective": math.nan,
            "final_full_mesh_test_rel_err": math.nan,
        }
    return {
        "name": name,
        "note": note,
        "epochs_completed": int(test_curve.size),
        "best_sampled_test": float(np.nanmin(test_curve)),
        "best_epoch": int(np.nanargmin(test_curve)),
        "final_sampled_test": float(test_curve[-1]),
        "final_train_objective": float(train_curve[-1]),
        "final_full_mesh_test_rel_err": extract_full_mesh(log_path),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    analysis_dir = repo_root / "analysis" / "crash_base_decomposition"
    rows = []
    for suffix, note in VARIANTS:
        rows.append(
            collect_row(
                f"crash_patchspectral_rescue_{suffix}",
                note,
                repo_root,
                analysis_dir / "logs" / f"{suffix}.log",
            )
        )
    reference_logs = {
        "crash_patchspectral_rescue_b4_a1_k32_c8192_topk8": repo_root / "analysis" / "crash_patchspectral_rescue_round2" / "logs" / "b4_a1_k32_c8192_topk8.log",
        "crash_patchspectral_rescue_j1_b4_base_k4_nodetach": repo_root / "analysis" / "crash_base_residual" / "logs" / "j1_b4_base_k4_nodetach.log",
    }
    for name, note in REFERENCES:
        rows.append(collect_row(name, note, repo_root, reference_logs[name]))

    analysis_dir.mkdir(parents=True, exist_ok=True)
    output_path = analysis_dir / "crash_base_decomposition_summary.csv"
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(output_path)


if __name__ == "__main__":
    main()
