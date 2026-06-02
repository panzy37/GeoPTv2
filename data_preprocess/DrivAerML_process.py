#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DrivAerML small surf+vol preprocessing

What this script does:
- For run_id in [1..max_runs]
  - check required surface/volume part0 files exist
  - skip runs listed in --processed_skip
  - load surface points/normals/pressure (downsampled)
  - load volume cell centers/pressure/velocity (downsampled)
  - apply coordinate transform (axis permutation + shift + scale)
  - compute unsigned SDF + direction for volume points w.r.t. surface points
  - crop volume points with an axis-aligned box
  - build features:
      volume: [x,y,z,sdf,dirx,diry,dirz]
      surface:[x,y,z,0,nx,ny,nz]
    and concatenate them into x
  - build supervision:
      volume: [p, ux, uy, uz]
      surface:[p, 0, 0, 0]
    and concatenate them into y
  - keep --keep_last_n rows with a configurable surface/volume sampling mode
  - save x_{run_id}.npy and y_{run_id}.npy into --output_dir

Outputs:
  output_dir/
    x_1.npy, y_1.npy, x_2.npy, y_2.npy, ...

Notes:
- Only uses "part0" for both surface and volume.
- The default stratified sampling mode keeps both surface and volume points.
  Use --sample_mode tail only when Surface_data/Volume_data already follow the
  official multi-part split layout closely enough for x[-70000:] to retain
  volume points.
"""

import argparse
import os
from typing import Set, List, Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors


# ---------------- Core math helpers ----------------
def transform(
        surf_points: np.ndarray,
        surf_normals: np.ndarray,
        vol_points: np.ndarray,
        target_len: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply your original coordinate transform:

    Positions:
      (x,y,z) -> (x,z,y)

    Normals:
      (nx,ny,nz) -> (nx,nz,ny)

    Then:
      - shift along new Y so min(Y)=0
      - scale by target_len / (extent of new Z)
      - center along new Z by subtracting mean(Z)
    """
    surf_points = np.asarray(surf_points, dtype=np.float64)
    surf_normals = np.asarray(surf_normals, dtype=np.float64)
    vol_points = np.asarray(vol_points, dtype=np.float64)

    new_surf_pos = np.empty_like(surf_points, dtype=np.float64)
    new_surf_nrm = np.empty_like(surf_normals, dtype=np.float64)
    new_vol_pos = np.empty_like(vol_points, dtype=np.float64)

    # positions: (x,y,z) -> (x,z,y)
    new_surf_pos[:, 0] = surf_points[:, 0]
    new_surf_pos[:, 1] = surf_points[:, 2]
    new_surf_pos[:, 2] = surf_points[:, 1]

    new_vol_pos[:, 0] = vol_points[:, 0]
    new_vol_pos[:, 1] = vol_points[:, 2]
    new_vol_pos[:, 2] = vol_points[:, 1]

    # normals: (nx,ny,nz) -> (nx,nz,ny)
    new_surf_nrm[:, 0] = surf_normals[:, 0]
    new_surf_nrm[:, 1] = surf_normals[:, 2]
    new_surf_nrm[:, 2] = surf_normals[:, 1]

    bound_max = np.max(new_surf_pos, axis=0)
    bound_min = np.min(new_surf_pos, axis=0)

    # shift along new Y
    new_surf_pos[:, 1] -= bound_min[1]
    new_vol_pos[:, 1] -= bound_min[1]

    # scale using extent of new X
    length = float(bound_max[0] - bound_min[0])
    if length <= 1e-12:
        raise RuntimeError(f"Degenerate extent for scaling: {length}")
    scale = float(target_len / length)

    new_surf_pos *= scale
    new_vol_pos *= scale

    # center along new Z
    z_avg = float(np.mean(new_surf_pos[:, 0]))
    new_surf_pos[:, 0] -= z_avg
    new_vol_pos[:, 0] -= z_avg

    return new_surf_pos, new_surf_nrm, new_vol_pos


def get_sdf(target: np.ndarray, boundary: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute unsigned distance to nearest boundary point, and direction vector.

    Returns:
      dists: (N,)
      dirs : (N,3)
    """
    boundary = np.asarray(boundary, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(boundary)
    dists, idx = nn.kneighbors(target)
    nearest = boundary[idx[:, 0]]

    dirs = (target - nearest) / (dists + 1e-8)
    return dists.reshape(-1), dirs


def filter_box(data: np.ndarray, sup: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filter points by an axis-aligned box (your original thresholds).
    """
    x_min, x_max = -3.0, 4.2
    y_min, y_max = 0.0, 2.5
    z_min, z_max = -1.5, 1.5

    mask = (
            (data[:, 0] >= x_min) & (data[:, 0] <= x_max) &
            (data[:, 1] >= y_min) & (data[:, 1] <= y_max) &
            (data[:, 2] >= z_min) & (data[:, 2] <= z_max)
    )
    return data[mask], sup[mask]


def _sample_indices(n_items: int, n_keep: int, rng: np.random.Generator) -> np.ndarray:
    n_keep = min(int(n_keep), int(n_items))
    if n_keep <= 0:
        return np.empty((0,), dtype=np.int64)
    if n_keep >= n_items:
        return np.arange(n_items, dtype=np.int64)
    return np.sort(rng.choice(n_items, size=n_keep, replace=False))


def sample_volume_surface(
        vol_x: np.ndarray,
        vol_y: np.ndarray,
        surf_x: np.ndarray,
        surf_y: np.ndarray,
        keep_n: int,
        mode: str,
        surface_fraction: float,
        seed: int,
        run_id: int,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Select points for one run while preserving volume/surface coverage.

    Modes:
      none       : keep all points
      tail       : old behavior, volume first then surface, keep last N
      random     : random sample from the concatenated volume+surface set
      stratified : sample surface and volume separately, then concatenate
    """
    x_all = np.concatenate((vol_x, surf_x), axis=0)
    y_all = np.concatenate((vol_y, surf_y), axis=0)
    if keep_n <= 0 or mode == "none" or x_all.shape[0] <= keep_n:
        return x_all, y_all, int(surf_x.shape[0]), int(vol_x.shape[0])

    if mode == "tail":
        x = x_all[-keep_n:, :]
        y = y_all[-keep_n:, :]
        surf_count = int((np.abs(x[:, 3]) <= 1e-12).sum())
        return x, y, surf_count, int(x.shape[0] - surf_count)

    rng = np.random.default_rng(seed + int(run_id))
    if mode == "random":
        idx = _sample_indices(x_all.shape[0], keep_n, rng)
        x = x_all[idx, :]
        y = y_all[idx, :]
        surf_count = int((np.abs(x[:, 3]) <= 1e-12).sum())
        return x, y, surf_count, int(x.shape[0] - surf_count)

    if mode != "stratified":
        raise ValueError(f"Unsupported sample_mode: {mode}")

    surface_fraction = min(max(float(surface_fraction), 0.0), 1.0)
    target_surf = int(round(keep_n * surface_fraction))
    n_surf = min(surf_x.shape[0], target_surf)
    n_vol = min(vol_x.shape[0], keep_n - n_surf)

    # Fill any shortage from the other pool.
    remaining = keep_n - n_surf - n_vol
    if remaining > 0:
        extra_surf = min(surf_x.shape[0] - n_surf, remaining)
        n_surf += extra_surf
        remaining -= extra_surf
    if remaining > 0:
        extra_vol = min(vol_x.shape[0] - n_vol, remaining)
        n_vol += extra_vol

    vol_idx = _sample_indices(vol_x.shape[0], n_vol, rng)
    surf_idx = _sample_indices(surf_x.shape[0], n_surf, rng)
    x = np.concatenate((vol_x[vol_idx], surf_x[surf_idx]), axis=0)
    y = np.concatenate((vol_y[vol_idx], surf_y[surf_idx]), axis=0)
    return x, y, int(n_surf), int(n_vol)


# ---------------- IO helpers ----------------
def parse_int_set(csv: str) -> Set[int]:
    """
    Parse comma-separated integers into a set.
    """
    csv = (csv or "").strip()
    if not csv:
        return set()
    return {int(x.strip()) for x in csv.split(",") if x.strip()}


def parse_int_list(spec: str) -> List[int]:
    """
    Parse comma/space-separated integers and ranges, e.g. "1,2,5-8".
    """
    spec = (spec or "").strip()
    if not spec:
        return []
    values = set()
    for token in spec.replace(",", " ").split():
        if "-" in token:
            start, end = token.split("-", 1)
            start_i = int(start)
            end_i = int(end)
            if end_i < start_i:
                raise ValueError(f"Invalid range: {token}")
            values.update(range(start_i, end_i + 1))
        else:
            values.add(int(token))
    return sorted(values)


def required_paths(surf_root: str, vol_root: str, run_id: int) -> Tuple[str, str]:
    """
    Return the two existence-check paths used by your original script.
    """
    vol_center_path = os.path.join(vol_root, f"run_{run_id}", f"run_{run_id}_cell_centers_part0.npy")
    surf_points_path = os.path.join(surf_root, f"run_{run_id}", f"boundary_{run_id}_points_part0.npy")
    return vol_center_path, surf_points_path


def load_run_part0(
        surf_root: str,
        vol_root: str,
        run_id: int,
        surf_step: int,
        vol_step: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load surface + volume arrays for one run_id (part0) with downsampling.
    """
    # ---- Surface ----
    surf_points = np.load(
        os.path.join(surf_root, f"run_{run_id}", f"boundary_{run_id}_points_part0.npy")
    )[::surf_step, :]
    surf_normals = np.load(
        os.path.join(surf_root, f"run_{run_id}", f"boundary_{run_id}_normals_part0.npy")
    )[::surf_step, :]
    surf_p = np.load(
        os.path.join(surf_root, f"run_{run_id}", f"boundary_{run_id}_pMeanTrim_part0.npy")
    )[::surf_step, None]
    surf_v = np.zeros((surf_p.shape[0], 3), dtype=surf_p.dtype)
    surf_super = np.concatenate((surf_p, surf_v), axis=-1)  # (Ns,4)

    # ---- Volume ----
    vol_points = np.load(
        os.path.join(vol_root, f"run_{run_id}", f"run_{run_id}_cell_centers_part0.npy")
    )[::vol_step, :]
    vol_p = np.load(
        os.path.join(vol_root, f"run_{run_id}", f"run_{run_id}_pMeanTrim_part0.npy")
    )[::vol_step, None]
    vol_v = np.load(
        os.path.join(vol_root, f"run_{run_id}", f"run_{run_id}_UMeanTrim_part0.npy")
    )[::vol_step, :]
    vol_super = np.concatenate((vol_p, vol_v), axis=-1)  # (Nv,4)

    return surf_points, surf_normals, surf_super, vol_points, vol_super


# ---------------- Main pipeline ----------------
def run_preprocess(args) -> None:
    os.makedirs(args.output_dir, exist_ok=True)

    processed_skip = parse_int_set(args.processed_skip)

    missing_data: List[int] = []
    remained_data: List[int] = []

    run_ids = parse_int_list(args.run_ids) if args.run_ids else list(range(1, args.max_runs + 1))

    for run_id in run_ids:
        vol_center_path, surf_points_path = required_paths(args.surf_root, args.vol_root, run_id)

        if (not os.path.exists(vol_center_path)) or (not os.path.exists(surf_points_path)):
            missing_data.append(run_id)
            print(f"[Missing] run_{run_id}")
            continue

        if run_id in processed_skip:
            print(f"[Skip processed] run_{run_id}")
            continue

        out_x = os.path.join(args.output_dir, f"x_{run_id}.npy")
        out_y = os.path.join(args.output_dir, f"y_{run_id}.npy")
        if args.skip_existing and os.path.exists(out_x) and os.path.exists(out_y):
            print(f"[Skip existing] run_{run_id}")
            continue

        remained_data.append(run_id)

        # Load arrays
        surf_points, surf_normals, surf_super, vol_points, vol_super = load_run_part0(
            args.surf_root, args.vol_root, run_id, args.surf_step, args.vol_step
        )

        # Transform
        surf_points, surf_normals, vol_points = transform(
            surf_points, surf_normals, vol_points, target_len=args.target_len
        )

        # SDF for volume points
        vol_sdf, vol_dir = get_sdf(vol_points, surf_points)

        # Volume features: [xyz, sdf, dir]
        init_ext = np.c_[vol_points, vol_sdf, vol_dir]  # (Nv,7)

        # Crop volume points
        init_ext, vol_super = filter_box(init_ext, vol_super)

        # Surface features: [xyz, 0, normal]
        init_surf = np.c_[
            surf_points,
            np.zeros((surf_points.shape[0], 1), dtype=surf_points.dtype),
            surf_normals,
        ]  # (Ns,7)

        x, y, surf_count, vol_count = sample_volume_surface(
            vol_x=init_ext,
            vol_y=vol_super,
            surf_x=init_surf,
            surf_y=surf_super,
            keep_n=args.keep_last_n,
            mode=args.sample_mode,
            surface_fraction=args.surface_fraction,
            seed=args.seed,
            run_id=run_id,
        )

        if args.dtype:
            x = x.astype(args.dtype, copy=False)
            y = y.astype(args.dtype, copy=False)

        np.save(out_x, x)
        np.save(out_y, y)

        print(
            f"[OK] run_{run_id} saved: x={x.shape} y={y.shape} "
            f"surface={surf_count} volume={vol_count}"
        )

    print("\n========== Summary ==========")
    print("missing_data:", missing_data)
    print("remained_data:", remained_data)
    print("len(remained_data):", len(remained_data))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DrivAerML preprocess (surface+volume part0 -> x_i/y_i)"
    )

    # ---- Configurable roots (what you asked for) ----
    parser.add_argument(
        "--surf_root",
        type=str,
        default="Surface_data/",
        help="Root directory of DrivAerML surface data",
    )
    parser.add_argument(
        "--vol_root",
        type=str,
        default="Volume_data/",
        help="Root directory of DrivAerML volume data",
    )
    parser.add_argument(
        "--output_dir",
        "--out_dir",
        "--save_root",
        dest="output_dir",
        type=str,
        default="./drivAerml_npys",
        help="Output directory to save x_{run_id}.npy and y_{run_id}.npy",
    )

    # ---- Run control ----
    parser.add_argument("--max_runs", type=int, default=500, help="Process run_1..run_{max_runs}")
    parser.add_argument("--run_ids", type=str, default="", help="Comma/space-separated run IDs or ranges, e.g. 1,2,5-8")
    parser.add_argument("--skip_existing", action="store_true", help="Skip if output x/y already exist")

    # ---- Downsampling ----
    parser.add_argument("--surf_step", type=int, default=10, help="Surface downsampling step")
    parser.add_argument("--vol_step", type=int, default=8, help="Volume downsampling step")

    # ---- Transform / selection ----
    parser.add_argument("--target_len", type=float, default=5.0, help="Target length used in scaling")
    parser.add_argument("--keep_last_n", type=int, default=70000, help="Keep/sample N rows; set <=0 to keep all")
    parser.add_argument(
        "--sample_mode",
        type=str,
        default="stratified",
        choices=("stratified", "random", "tail", "none"),
        help="Point selection mode after volume/surface concatenation",
    )
    parser.add_argument(
        "--surface_fraction",
        type=float,
        default=0.6,
        help="Surface fraction used by --sample_mode stratified",
    )
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=("float16", "float32", "float64"),
        help="Saved numpy dtype",
    )

    # ---- Skip list ----
    parser.add_argument(
        "--processed_skip",
        type=str,
        default="",
        help="Comma-separated run IDs that have already been processed and should be skipped",
    )

    return parser


def main():
    parser = build_argparser()
    args = parser.parse_args()
    run_preprocess(args)


if __name__ == "__main__":
    main()
