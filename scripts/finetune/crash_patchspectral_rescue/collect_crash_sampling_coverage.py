#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np


VARIANTS = [
    ("n0_m3_dynamic100k", "m3 with eight rotating disjoint 100k training views"),
    ("n1_m3_stratified200k", "m3 with 200k spatial/hotspot/random stratified points"),
    ("n2_m3_stratified200k_ema", "stratified 200k m3 with late-stage EMA checkpoint"),
]
REFERENCES = [
    ("crash_patchspectral_rescue_m3_aux_multilayer_decay", "previous m3 best"),
    ("crash_patchspectral_rescue_b4_a1_k32_c8192_topk8", "b4 baseline"),
]
FULL_MESH_PATTERN = re.compile(r"^test rel_err:(.+)$")


def load_curve(path: Path):
    return np.asarray(np.load(path), dtype=float) if path.exists() else None


def full_mesh_error(path: Path) -> float:
    if not path.exists():
        return math.nan
    values = []
    for line in path.read_text(errors="ignore").splitlines():
        match = FULL_MESH_PATTERN.match(line.strip())
        if match:
            try:
                values.append(float(match.group(1)))
            except ValueError:
                pass
    return values[-1] if values else math.nan


def make_row(name, note, repo_root, log_path):
    train = load_curve(repo_root / "training_logs" / f"{name}_train_loss.npy")
    test = load_curve(repo_root / "training_logs" / f"{name}_test_loss.npy")
    if train is None or test is None:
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
        "epochs_completed": int(test.size),
        "best_sampled_test": float(np.nanmin(test)),
        "best_epoch": int(np.nanargmin(test)),
        "final_sampled_test": float(test[-1]),
        "final_train_objective": float(train[-1]),
        "final_full_mesh_test_rel_err": full_mesh_error(log_path),
    }


def main():
    repo_root = Path(__file__).resolve().parents[3]
    analysis_dir = repo_root / "analysis" / "crash_sampling_coverage"
    rows = [
        make_row(
            f"crash_patchspectral_rescue_{suffix}",
            note,
            repo_root,
            analysis_dir / "logs" / f"{suffix}.log",
        )
        for suffix, note in VARIANTS
    ]
    reference_logs = {
        "crash_patchspectral_rescue_m3_aux_multilayer_decay": repo_root / "analysis" / "crash_auxiliary_improvements" / "logs" / "m3_aux_multilayer_decay.log",
        "crash_patchspectral_rescue_b4_a1_k32_c8192_topk8": repo_root / "analysis" / "crash_patchspectral_rescue_round2" / "logs" / "b4_a1_k32_c8192_topk8.log",
    }
    rows.extend(make_row(name, note, repo_root, reference_logs[name]) for name, note in REFERENCES)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    output = analysis_dir / "crash_sampling_coverage_summary.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
