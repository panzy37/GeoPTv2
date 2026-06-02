#!/usr/bin/env python
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch


def _set_eval_modules(exp):
    modules = [
        exp.model,
        getattr(exp, "learnable_dynamics_prompt", None),
        getattr(exp, "learnable_prompt_fusion", None),
        getattr(exp, "rff_spectral_branch", None),
        getattr(exp, "patch_spectral_adapter", None),
        getattr(exp, "crash_aligned_prompt", None),
        getattr(exp, "prompt_adapter", None),
        getattr(exp, "prompt_calibrator", None),
        getattr(exp, "local_dynamics_nonlocal", None),
        getattr(exp, "condition_adapter", None),
        getattr(exp, "output_residual_head", None),
        getattr(exp, "crash_angle_head", None),
        getattr(exp, "parity_head", None),
        getattr(exp, "hodge_projector", None),
        getattr(exp, "weak_form", None),
        getattr(exp, "dtchull_physics", None),
        getattr(exp, "light_physics", None),
        getattr(exp, "dtchull_full_physics", None),
        getattr(exp, "nasa_full_physics", None),
        getattr(exp, "aircraft_full_physics", None),
        getattr(exp, "crash_full_physics", None),
        getattr(exp, "condition_consistency", None),
    ]
    for module in modules:
        if module is not None:
            module.eval()


def _tensor_list(tensor):
    return [float(x) for x in tensor.detach().cpu().reshape(-1).tolist()]


def _load_patch_spectral_compat(module, patch_state):
    current = module.state_dict()
    mapped = {}
    for key, value in current.items():
        if key.startswith("cond_proj.") and key not in patch_state:
            mapped[key] = torch.zeros_like(value)
    old_freq = any(key.startswith("freq_") for key in patch_state)
    if old_freq:
        for key, value in patch_state.items():
            new_key = key
            if key.startswith("freq_norm."):
                new_key = key.replace("freq_norm.", "dct_norm.", 1)
            elif key.startswith("freq_adapter."):
                new_key = key.replace("freq_adapter.", "dct_adapter.", 1)
            if new_key in current and current[new_key].shape == value.shape:
                mapped[new_key] = value
        updated = dict(current)
        updated.update(mapped)
        module.load_state_dict(updated, strict=True)
        print(
            f"[CompatLoad] mapped old PatchSpectralAdapter checkpoint keys={len(mapped)} "
            f"old_freq=True",
            flush=True,
        )
        return
    if mapped:
        for key, value in patch_state.items():
            if key in current and current[key].shape == value.shape:
                mapped[key] = value
        updated = dict(current)
        updated.update(mapped)
        module.load_state_dict(updated, strict=True)
        print(
            f"[CompatLoad] filled missing PatchSpectralAdapter keys={len(mapped)}",
            flush=True,
        )
        return
    module.load_state_dict(patch_state)


def _load_checkpoint_compat(exp):
    name = exp._checkpoint_name()
    path = exp._resolve_checkpoint_path(name)
    state = torch.load(path, map_location="cpu")
    if not (isinstance(state, dict) and "model" in state):
        exp.model.load_state_dict(state)
        return
    exp.model.load_state_dict(state["model"])
    if exp.learnable_dynamics_prompt is not None and "learnable_dynamics_prompt" in state:
        exp.learnable_dynamics_prompt.load_state_dict(state["learnable_dynamics_prompt"])
    if exp.learnable_prompt_fusion is not None and "learnable_prompt_fusion" in state:
        exp.learnable_prompt_fusion.load_state_dict(state["learnable_prompt_fusion"])
    if exp.rff_spectral_branch is not None and "rff_spectral_branch" in state:
        exp.rff_spectral_branch.load_state_dict(state["rff_spectral_branch"])
    if exp.patch_spectral_adapter is not None and "patch_spectral_adapter" in state:
        _load_patch_spectral_compat(exp.patch_spectral_adapter, state["patch_spectral_adapter"])
    if exp.prompt_calibrator is not None and "prompt_calibrator" in state:
        exp.prompt_calibrator.load_state_dict(state["prompt_calibrator"])
    if exp.local_dynamics_nonlocal is not None and "local_dynamics_nonlocal" in state:
        exp.local_dynamics_nonlocal.load_state_dict(state["local_dynamics_nonlocal"])
    if exp.prompt_adapter is not None and "prompt_adapter" in state:
        exp.prompt_adapter.load_state_dict(state["prompt_adapter"])
    if exp.condition_adapter is not None and "condition_adapter" in state:
        exp.condition_adapter.load_adapter_state_dict(state["condition_adapter"])
    if exp.output_residual_head is not None and "output_residual_head" in state:
        exp.output_residual_head.load_state_dict(state["output_residual_head"])
    if exp.crash_angle_head is not None and "crash_angle_head" in state:
        exp.crash_angle_head.load_state_dict(state["crash_angle_head"])
    if exp.parity_head is not None and "parity_head" in state:
        exp.parity_head.load_state_dict(state["parity_head"])
    if exp.crash_aligned_prompt is not None and "crash_aligned_prompt" in state:
        exp.crash_aligned_prompt.load_state_dict(state["crash_aligned_prompt"])
    exp.retrieval_index = None


def main():
    parser = argparse.ArgumentParser(
        description="Record per-case AirCraft test metrics for a GeoPT checkpoint.",
        add_help=True,
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--full_mesh", action="store_true")
    parser.add_argument("--case_offset", type=int, default=None)
    known, run_args = parser.parse_known_args()

    project_root = os.getcwd()
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    sys.argv = ["run.py"] + run_args
    import run
    from exp.GeoPT_finetune import Exp_Steady

    args = run.args
    run.set_random_seed(args.seed)
    exp = Exp_Steady(args)
    _load_checkpoint_compat(exp)
    exp._ensure_retrieval_index()
    _set_eval_modules(exp)

    loader = exp.test_loader_full if known.full_mesh else exp.test_loader
    case_offset = known.case_offset
    if case_offset is None:
        case_offset = int(getattr(args, "ntrain", 0))

    os.makedirs(os.path.dirname(os.path.abspath(known.output)), exist_ok=True)
    rows = []
    with torch.no_grad():
        for local_case_id, (pos, fx, cond, y) in enumerate(loader):
            pos = pos.cuda()
            fx = fx.cuda()
            cond = cond.cuda()
            y = y.cuda()
            out, y, _ = exp._forward_batch(
                pos,
                fx,
                cond,
                y=y,
                apply_hodge=exp._should_apply_hodge("eval"),
                return_stats=True,
            )
            diff = out - y
            bsz = out.shape[0]
            flat_diff = diff.reshape(bsz, -1)
            flat_y = y.reshape(bsz, -1)
            rel_l2 = torch.linalg.vector_norm(flat_diff, dim=1) / torch.linalg.vector_norm(flat_y, dim=1).clamp_min(1e-8)
            mse = diff.pow(2).mean(dim=(1, 2))
            mae = diff.abs().mean(dim=(1, 2))
            ch_rel_l2 = torch.linalg.vector_norm(diff, dim=1) / torch.linalg.vector_norm(y, dim=1).clamp_min(1e-8)
            ch_mae = diff.abs().mean(dim=1)

            for b in range(bsz):
                row = {
                    "label": known.label,
                    "local_case_id": local_case_id * bsz + b,
                    "global_case_id": case_offset + local_case_id * bsz + b,
                    "n_points": int(out.shape[1]),
                    "rel_l2": float(rel_l2[b].item()),
                    "mse": float(mse[b].item()),
                    "mae": float(mae[b].item()),
                }
                cond_values = _tensor_list(cond[b])
                for i, value in enumerate(cond_values):
                    row[f"cond_{i}"] = value
                for i, value in enumerate(_tensor_list(ch_rel_l2[b])):
                    row[f"ch{i}_rel_l2"] = value
                for i, value in enumerate(_tensor_list(ch_mae[b])):
                    row[f"ch{i}_mae"] = value
                rows.append(row)
                print(
                    f"{known.label} case={row['global_case_id']} "
                    f"rel_l2={row['rel_l2']:.8f} mse={row['mse']:.8f} mae={row['mae']:.8f}",
                    flush=True,
                )

    fieldnames = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "label",
        "local_case_id",
        "global_case_id",
        "n_points",
        "rel_l2",
        "mse",
        "mae",
    ]
    fieldnames = preferred + [name for name in fieldnames if name not in preferred]
    with open(known.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    rel_values = np.array([row["rel_l2"] for row in rows], dtype=np.float64)
    summary = {
        "label": known.label,
        "output": known.output,
        "full_mesh": bool(known.full_mesh),
        "num_cases": int(len(rows)),
        "mean_rel_l2": float(rel_values.mean()),
        "median_rel_l2": float(np.median(rel_values)),
        "std_rel_l2": float(rel_values.std()),
        "min_rel_l2": float(rel_values.min()),
        "max_rel_l2": float(rel_values.max()),
    }
    summary_path = os.path.splitext(known.output)[0] + "_summary.json"
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
