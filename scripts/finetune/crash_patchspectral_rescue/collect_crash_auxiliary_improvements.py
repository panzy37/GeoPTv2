#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np


VARIANTS = [
    ("m0_aux_seed123", "pure auxiliary repeat with seed 123"),
    ("m1_aux_cosine_decay", "pure auxiliary with cosine decay over the final 50 epochs"),
    ("m2_aux_smooth_hotspot", "discarded smooth-field and hotspot-residual auxiliary heads"),
    ("m3_aux_multilayer_decay", "layer-4 label plus layer-2 smooth auxiliary heads with cosine decay"),
]

REFERENCES = [
    ("crash_patchspectral_rescue_k0_b4_aux_only", "current pure auxiliary best; seed 42"),
    ("crash_patchspectral_rescue_b4_a1_k32_c8192_topk8", "b4 without intermediate auxiliary supervision"),
]

FULL_MESH_PATTERN = re.compile(r"^test rel_err:(.+)$")


def load_curve(path: Path) -> np.ndarray | None:
    return np.asarray(np.load(path), dtype=float) if path.exists() else None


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


def row(name: str, note: str, repo_root: Path, log_path: Path) -> dict[str, object]:
    test_curve = load_curve(repo_root / "training_logs" / f"{name}_test_loss.npy")
    train_curve = load_curve(repo_root / "training_logs" / f"{name}_train_loss.npy")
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
    analysis_dir = repo_root / "analysis" / "crash_auxiliary_improvements"
    rows = [
        row(
            f"crash_patchspectral_rescue_{suffix}",
            note,
            repo_root,
            analysis_dir / "logs" / f"{suffix}.log",
        )
        for suffix, note in VARIANTS
    ]
    reference_logs = {
        "crash_patchspectral_rescue_k0_b4_aux_only": repo_root / "analysis" / "crash_base_decomposition" / "logs" / "k0_b4_aux_only.log",
        "crash_patchspectral_rescue_b4_a1_k32_c8192_topk8": repo_root / "analysis" / "crash_patchspectral_rescue_round2" / "logs" / "b4_a1_k32_c8192_topk8.log",
    }
    rows.extend(row(name, note, repo_root, reference_logs[name]) for name, note in REFERENCES)

    analysis_dir.mkdir(parents=True, exist_ok=True)
    output_path = analysis_dir / "crash_auxiliary_improvements_summary.csv"
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(output_path)


if __name__ == "__main__":
    main()
