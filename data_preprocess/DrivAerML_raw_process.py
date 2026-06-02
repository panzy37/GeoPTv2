#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Preprocess raw DrivAerML files into GeoPT x_i.npy / y_i.npy files.

Input layout:
  raw_root/
    run_1/
      boundary_1.vtp
      volume_1.vtu.00.part
      volume_1.vtu.01.part

Output layout:
  output_dir/
    x_1.npy
    y_1.npy

The script joins volume_i.vtu.*.part into volume_i.vtu only while processing a
run, then deletes the joined file by default to avoid doubling disk usage.
"""

import argparse
import gc
import os
import re
import shutil
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pyvista as pv
from sklearn.neighbors import NearestNeighbors


DEFAULT_DATA_ROOT = "/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data"
PART_SPLIT_SIZE = 25 * 1024 ** 3

GEOPT_DRIVAERML_RUNS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
    39, 40, 41, 42, 43, 46, 47, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 59,
    61, 62, 63, 65, 66, 68, 69, 74, 75, 76, 77, 78, 85, 86, 87, 88, 89, 90,
    91, 92, 93, 101, 102, 103, 104, 44, 134, 135, 136, 137, 138, 139, 140,
    141, 142, 143, 145, 146, 149, 150, 151, 152, 153, 154, 155, 156, 106,
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    122, 123, 124, 125, 127, 128, 129, 130, 131, 132,
]


def parse_tokens(raw: str) -> List[str]:
    return [token for token in re.split(r"[\s,]+", raw.strip()) if token]


def parse_run_ids(raw: str) -> List[int]:
    return sorted(dict.fromkeys(int(token) for token in parse_tokens(raw)))


def mode_run_ids(mode: str) -> List[int]:
    mode = mode.lower()
    if mode == "used":
        return sorted(dict.fromkeys(GEOPT_DRIVAERML_RUNS[:100] + GEOPT_DRIVAERML_RUNS[-20:]))
    if mode == "loader":
        return sorted(dict.fromkeys(GEOPT_DRIVAERML_RUNS))
    raise ValueError(f"Unsupported mode: {mode}. Expected 'used' or 'loader'.")


def read_mesh(path: Path) -> pv.DataSet:
    ext = path.suffix.lower()
    if ext in (".vtk", ".vtm", ".vtu", ".vtp"):
        return pv.read(str(path), force_ext=ext)
    return pv.read(str(path))


def join_volume_parts(run_dir: Path, run_id: int) -> Tuple[Path, bool]:
    volume_path = run_dir / f"volume_{run_id}.vtu"
    part_paths = sorted(run_dir.glob(f"volume_{run_id}.vtu.*.part"))

    if not part_paths:
        if volume_path.exists() and volume_path.stat().st_size > 0:
            return volume_path, False
        raise FileNotFoundError(
            f"No volume parts found for run_{run_id}: {run_dir}/volume_{run_id}.vtu.*.part"
        )

    last_part = part_paths[-1]
    if last_part.stat().st_size == PART_SPLIT_SIZE:
        suffix_match = re.search(r"\.vtu\.(\d+)\.part$", last_part.name)
        next_part = None
        if suffix_match:
            next_suffix = int(suffix_match.group(1)) + 1
            next_part = run_dir / f"volume_{run_id}.vtu.{next_suffix:02d}.part"
        hint = f" Missing next part: {next_part}" if next_part is not None else ""
        raise FileNotFoundError(
            f"The last local volume part for run_{run_id} is exactly 25GiB "
            f"({last_part}), so the joined VTU would be truncated.{hint}\n"
            "Download the missing extra part and rerun preprocessing."
        )

    if volume_path.exists() and volume_path.stat().st_size > 0:
        expected_size = sum(part_path.stat().st_size for part_path in part_paths)
        if volume_path.stat().st_size == expected_size:
            return volume_path, False
        print(
            f"[Rebuild joined volume] {volume_path} size does not match local parts",
            flush=True,
        )
        volume_path.unlink()

    tmp_path = run_dir / f"volume_{run_id}.vtu.tmp"
    print(f"[Join] run_{run_id}: {len(part_paths)} parts -> {volume_path}", flush=True)
    with open(tmp_path, "wb") as dst:
        for part_path in part_paths:
            with open(part_path, "rb") as src:
                shutil.copyfileobj(src, dst, length=64 * 1024 * 1024)
    os.replace(tmp_path, volume_path)
    return volume_path, True


def array_names(ds: pv.DataSet) -> str:
    return (
        f"point_data={list(ds.point_data.keys())}, "
        f"cell_data={list(ds.cell_data.keys())}, "
        f"field_data={list(ds.field_data.keys())}"
    )


def locate_array(ds: pv.DataSet, candidates: Sequence[str], prefer: str) -> Tuple[str, str]:
    locations = [prefer, "cell" if prefer == "point" else "point"]
    containers = {"point": ds.point_data, "cell": ds.cell_data}

    for location in locations:
        for candidate in candidates:
            if candidate in containers[location]:
                return candidate, location

    lowered = {candidate.lower(): candidate for candidate in candidates}
    for location in locations:
        for key in containers[location].keys():
            if key.lower() in lowered:
                return key, location

    raise KeyError(f"Cannot find any of {list(candidates)}. Available arrays: {array_names(ds)}")


def surface_arrays(
        surf: pv.DataSet,
        pressure_fields: Sequence[str],
        normal_fields: Sequence[str],
        surf_step: int,
        dtype: np.dtype,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_name, p_location = locate_array(surf, pressure_fields, prefer="point")
    if p_location == "cell":
        surf = surf.cell_data_to_point_data(pass_cell_data=True)
    pressure = np.asarray(surf.point_data[p_name])
    if pressure.ndim > 1:
        pressure = pressure[:, 0]

    try:
        n_name, n_location = locate_array(surf, normal_fields, prefer="point")
        if n_location == "cell":
            surf = surf.cell_data_to_point_data(pass_cell_data=True)
        normals = np.asarray(surf.point_data[n_name])
    except KeyError:
        if not isinstance(surf, pv.PolyData):
            surf = surf.extract_surface()
        surf = surf.compute_normals(point_normals=True, cell_normals=False, inplace=False)
        normals = np.asarray(surf.point_data["Normals"])

    points = np.asarray(surf.points)
    return (
        points[::surf_step, :].astype(dtype, copy=False),
        normals[::surf_step, :3].astype(dtype, copy=False),
        pressure[::surf_step].reshape(-1, 1).astype(dtype, copy=False),
    )


def volume_arrays(
        volume: pv.DataSet,
        pressure_fields: Sequence[str],
        velocity_fields: Sequence[str],
        vol_step: int,
        max_volume_cells: int,
        dtype: np.dtype,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_name, p_location = locate_array(volume, pressure_fields, prefer="cell")
    u_name, u_location = locate_array(volume, velocity_fields, prefer="cell")
    if p_location == "point" or u_location == "point":
        volume = volume.point_data_to_cell_data(pass_point_data=True)

    cell_ids = np.arange(0, volume.n_cells, vol_step, dtype=np.int64)
    if max_volume_cells > 0 and cell_ids.size > max_volume_cells:
        cell_ids = cell_ids[:max_volume_cells]

    sampled = volume.extract_cells(cell_ids)
    centers = np.asarray(sampled.cell_centers().points)
    pressure = np.asarray(sampled.cell_data[p_name])
    velocity = np.asarray(sampled.cell_data[u_name])

    if pressure.ndim > 1:
        pressure = pressure[:, 0]
    if velocity.ndim == 1:
        raise ValueError(f"Velocity field {u_name!r} is scalar; expected a vector field.")

    return (
        centers.astype(dtype, copy=False),
        pressure.reshape(-1, 1).astype(dtype, copy=False),
        velocity[:, :3].astype(dtype, copy=False),
    )


def transform(
        surf_points: np.ndarray,
        surf_normals: np.ndarray,
        vol_points: np.ndarray,
        target_len: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    new_surf_pos = np.empty_like(surf_points)
    new_surf_nrm = np.empty_like(surf_normals)
    new_vol_pos = np.empty_like(vol_points)

    new_surf_pos[:, 0] = surf_points[:, 0]
    new_surf_pos[:, 1] = surf_points[:, 2]
    new_surf_pos[:, 2] = surf_points[:, 1]
    new_vol_pos[:, 0] = vol_points[:, 0]
    new_vol_pos[:, 1] = vol_points[:, 2]
    new_vol_pos[:, 2] = vol_points[:, 1]

    new_surf_nrm[:, 0] = surf_normals[:, 0]
    new_surf_nrm[:, 1] = surf_normals[:, 2]
    new_surf_nrm[:, 2] = surf_normals[:, 1]

    bound_max = np.max(new_surf_pos, axis=0)
    bound_min = np.min(new_surf_pos, axis=0)
    new_surf_pos[:, 1] -= bound_min[1]
    new_vol_pos[:, 1] -= bound_min[1]

    length = float(bound_max[0] - bound_min[0])
    if length <= 1e-12:
        raise RuntimeError(f"Degenerate extent for scaling: {length}")
    scale = float(target_len / length)
    new_surf_pos *= scale
    new_vol_pos *= scale

    x_avg = float(np.mean(new_surf_pos[:, 0]))
    new_surf_pos[:, 0] -= x_avg
    new_vol_pos[:, 0] -= x_avg
    return new_surf_pos, new_surf_nrm, new_vol_pos


def crop_volume(points: np.ndarray, supervisions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mask = (
        (points[:, 0] >= -3.0) & (points[:, 0] <= 4.2) &
        (points[:, 1] >= 0.0) & (points[:, 1] <= 2.5) &
        (points[:, 2] >= -1.5) & (points[:, 2] <= 1.5)
    )
    return points[mask], supervisions[mask]


def get_sdf(target: np.ndarray, boundary: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(boundary)
    dists, idx = nn.kneighbors(target)
    nearest = boundary[idx[:, 0]]
    dirs = (target - nearest) / (dists + 1e-8)
    return dists.reshape(-1, 1), dirs


def make_fixed_size(
        x: np.ndarray,
        y: np.ndarray,
        keep_points: int,
        seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if keep_points <= 0:
        return x, y
    if x.shape[0] >= keep_points:
        return x[-keep_points:, :], y[-keep_points:, :]
    if x.shape[0] == 0:
        raise RuntimeError("No points left after preprocessing.")

    rng = np.random.default_rng(seed)
    pad = rng.choice(x.shape[0], size=keep_points - x.shape[0], replace=True)
    return np.concatenate([x, x[pad]], axis=0), np.concatenate([y, y[pad]], axis=0)


def process_run(args, run_id: int) -> None:
    out_x = Path(args.output_dir) / f"x_{run_id}.npy"
    out_y = Path(args.output_dir) / f"y_{run_id}.npy"
    if not args.overwrite and out_x.exists() and out_y.exists():
        print(f"[Skip existing] run_{run_id}", flush=True)
        return

    dtype = np.dtype(args.dtype)
    run_dir = Path(args.raw_root) / f"run_{run_id}"
    boundary_path = run_dir / f"boundary_{run_id}.vtp"
    if not boundary_path.exists():
        raise FileNotFoundError(f"Missing boundary file: {boundary_path}")

    print(f"[Read surface] run_{run_id}", flush=True)
    surf = read_mesh(boundary_path)
    surf_points, surf_normals, surf_p = surface_arrays(
        surf=surf,
        pressure_fields=parse_tokens(args.pressure_fields),
        normal_fields=parse_tokens(args.normal_fields),
        surf_step=args.surf_step,
        dtype=dtype,
    )
    del surf
    gc.collect()

    volume_path, created_volume = join_volume_parts(run_dir, run_id)
    try:
        print(f"[Read volume] run_{run_id}", flush=True)
        volume = read_mesh(volume_path)
        vol_points, vol_p, vol_u = volume_arrays(
            volume=volume,
            pressure_fields=parse_tokens(args.pressure_fields),
            velocity_fields=parse_tokens(args.velocity_fields),
            vol_step=args.vol_step,
            max_volume_cells=args.max_volume_cells,
            dtype=dtype,
        )
        del volume
        gc.collect()
    finally:
        if created_volume and not args.keep_joined_volume and volume_path.exists():
            volume_path.unlink()
            print(f"[Delete joined volume] {volume_path}", flush=True)

    vol_super = np.concatenate([vol_p, vol_u], axis=-1)
    surf_super = np.concatenate(
        [surf_p, np.zeros((surf_p.shape[0], 3), dtype=dtype)],
        axis=-1,
    )

    surf_points, surf_normals, vol_points = transform(
        surf_points=surf_points,
        surf_normals=surf_normals,
        vol_points=vol_points,
        target_len=args.target_len,
    )
    vol_points, vol_super = crop_volume(vol_points, vol_super)

    print(
        f"[Build] run_{run_id}: surface={surf_points.shape[0]} volume_after_crop={vol_points.shape[0]}",
        flush=True,
    )
    vol_sdf, vol_dir = get_sdf(vol_points, surf_points)
    x_vol = np.concatenate([vol_points, vol_sdf.astype(dtype, copy=False), vol_dir.astype(dtype, copy=False)], axis=-1)
    x_surf = np.concatenate(
        [surf_points, np.zeros((surf_points.shape[0], 1), dtype=dtype), surf_normals],
        axis=-1,
    )
    x = np.concatenate([x_vol, x_surf], axis=0).astype(dtype, copy=False)
    y = np.concatenate([vol_super, surf_super], axis=0).astype(dtype, copy=False)
    x, y = make_fixed_size(x, y, keep_points=args.keep_points, seed=args.seed + run_id)

    np.save(out_x, x)
    np.save(out_y, y)
    print(f"[OK] run_{run_id}: x={x.shape} y={y.shape}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Raw DrivAerML -> GeoPT npy preprocessing")
    parser.add_argument("--raw_root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(DEFAULT_DATA_ROOT, "drivAerml_npys"),
    )
    parser.add_argument("--mode", choices=["used", "loader"], default="used")
    parser.add_argument("--run_ids", type=str, default="", help="Comma/space-separated run ids")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep_joined_volume", action="store_true")
    parser.add_argument("--surf_step", type=int, default=10)
    parser.add_argument("--vol_step", type=int, default=8)
    parser.add_argument("--max_volume_cells", type=int, default=0)
    parser.add_argument("--keep_points", type=int, default=70000)
    parser.add_argument("--target_len", type=float, default=5.0)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--pressure_fields",
        type=str,
        default="pMeanTrim,CpMeanTrim,p,pressure,Pressure",
    )
    parser.add_argument(
        "--velocity_fields",
        type=str,
        default="UMeanTrim,U,velocity,Velocity",
    )
    parser.add_argument(
        "--normal_fields",
        type=str,
        default="Normals,normals,normal,Normal",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    run_ids = parse_run_ids(args.run_ids) if args.run_ids else mode_run_ids(args.mode)
    print(f"raw_root   : {args.raw_root}")
    print(f"output_dir : {args.output_dir}")
    print(f"run_count  : {len(run_ids)}")
    print("run_ids    :", ",".join(map(str, run_ids)))
    for run_id in run_ids:
        process_run(args, run_id)


if __name__ == "__main__":
    main()
