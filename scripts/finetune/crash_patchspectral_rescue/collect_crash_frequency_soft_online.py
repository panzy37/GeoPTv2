#!/usr/bin/env python
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np


VARIANTS = [
    ("f0_dynamic8_frequency", "dynamic m3 hard-OHEM plus local Haar output loss"),
    ("f1_dynamic8_soft_ohem", "dynamic m3 with continuous residual weighting instead of hard OHEM"),
    ("f2_online_repartition_ohem", "dynamic m3 hard-OHEM with cycle-shifted online point windows"),
]
REFERENCES = [
    ("crash_patchspectral_rescue_e2_dynamic8_m3_ohem", "current hard-OHEM best"),
    ("crash_patchspectral_rescue_n0_m3_dynamic100k", "dynamic m3 without OHEM"),
]
FULL_MESH_PATTERN = re.compile(r"^test rel_err:(.+)$")


def curve(path):
    return np.asarray(np.load(path), dtype=float) if path.exists() else None


def full_mesh(path):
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


def collect(name, note, root, log):
    train = curve(root / "training_logs" / f"{name}_train_loss.npy")
    test = curve(root / "training_logs" / f"{name}_test_loss.npy")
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
        "final_full_mesh_test_rel_err": full_mesh(log),
    }


def main():
    root = Path(__file__).resolve().parents[3]
    analysis = root / "analysis" / "crash_frequency_soft_online"
    rows = [
        collect(
            f"crash_patchspectral_rescue_{suffix}",
            note,
            root,
            analysis / "logs" / f"{suffix}.log",
        )
        for suffix, note in VARIANTS
    ]
    references = {
        "crash_patchspectral_rescue_e2_dynamic8_m3_ohem": root / "analysis" / "crash_dynamic_aux_ohem" / "logs" / "e2_dynamic8_m3_ohem.log",
        "crash_patchspectral_rescue_n0_m3_dynamic100k": root / "analysis" / "crash_sampling_coverage" / "logs" / "n0_m3_dynamic100k.log",
    }
    rows.extend(collect(name, note, root, references[name]) for name, note in REFERENCES)
    analysis.mkdir(parents=True, exist_ok=True)
    output = analysis / "crash_frequency_soft_online_summary.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
