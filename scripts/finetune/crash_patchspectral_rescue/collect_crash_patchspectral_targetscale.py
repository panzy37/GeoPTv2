#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np


VARIANTS = [
    ("e0_b4_maxabs", "b4 base with MaxAbsNormalizer"),
    ("e1_b4_minmax", "b4 base with MinMaxNormalizer"),
    ("e2_b4_log1p_maxabs", "b4 base with log1p + MaxAbsNormalizer"),
    ("e3_b4_log1p_minmax", "b4 base with log1p + MinMaxNormalizer"),
]

REFERENCES = [
    ("crash_patchspectral_rescue_b4_a1_k32_c8192_topk8", "round2 best b4 (UnitTransformer)"),
    ("crash_patchspectral_rescue_a1_plain_outres_l4_impact_lr1e3", "round1 best a1"),
    ("crash_geopt_transolver_new_data", "plain baseline"),
]

FULL_MESH_PATTERN = re.compile(r"^test rel_err:(.+)$")


def _load_curve(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.asarray(np.load(path), dtype=float)


def _extract_full_mesh_rel_err(log_path: Path) -> float:
    if not log_path.exists():
        return math.nan
    matches = []
    for line in log_path.read_text(errors="ignore").splitlines():
        m = FULL_MESH_PATTERN.match(line.strip())
        if m:
            try:
                matches.append(float(m.group(1)))
            except ValueError:
                pass
    if not matches:
        return math.nan
    return matches[-1]


def _curve_stats(name: str, note: str, root: Path, log_path: Path) -> dict[str, object]:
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
            "final_full_mesh_test_rel_err": math.nan,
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
        "final_full_mesh_test_rel_err": _extract_full_mesh_rel_err(log_path),
        "checkpoint_exists": (root.parent / "checkpoints" / f"{name}.pt").exists(),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    log_root = repo_root / "training_logs"
    analysis_dir = repo_root / "analysis" / "crash_patchspectral_targetscale"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for suffix, note in VARIANTS:
        log_path = analysis_dir / "logs" / f"{suffix}.log"
        rows.append(_curve_stats(f"crash_patchspectral_rescue_{suffix}", note, log_root, log_path))
    ref_logs = {
        "crash_patchspectral_rescue_b4_a1_k32_c8192_topk8": repo_root / "analysis" / "crash_patchspectral_rescue_round2" / "logs" / "b4_a1_k32_c8192_topk8.log",
        "crash_patchspectral_rescue_a1_plain_outres_l4_impact_lr1e3": repo_root / "analysis" / "crash_patchspectral_rescue" / "logs" / "a1_plain_outres_l4_impact_lr1e3.log",
        "crash_geopt_transolver_new_data": repo_root / "training_logs" / "crash_geopt_transolver_new_data.log",
    }
    for name, note in REFERENCES:
        rows.append(_curve_stats(name, note, log_root, ref_logs.get(name, Path(""))))

    out_csv = analysis_dir / "crash_patchspectral_targetscale_summary.csv"
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(out_csv)


if __name__ == "__main__":
    main()
