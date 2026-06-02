#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert raw DrivAerML run_i files to the part0 npy layout expected by
DrivAerML_process.py.

By default, this writes the full raw surface/volume arrays as part0. This is
the practical format needed by the current DrivAerML_process.py, because that
script only reads part0 and then downsamples/crops/keeps 70000 points.

Input:
  raw_root/run_i/boundary_i.vtp
  raw_root/run_i/volume_i.vtu.*.part

Output:
  surface_root/run_i/boundary_i_points_part0.npy
  surface_root/run_i/boundary_i_normals_part0.npy
  surface_root/run_i/boundary_i_pMeanTrim_part0.npy
  volume_root/run_i/run_i_cell_centers_part0.npy
  volume_root/run_i/run_i_pMeanTrim_part0.npy
  volume_root/run_i/run_i_UMeanTrim_part0.npy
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
    run_ids = set()
    for token in parse_tokens(raw):
        if "-" in token:
            start, end = token.split("-", 1)
            start_i = int(start)
            end_i = int(end)
            if end_i < start_i:
                raise ValueError(f"Invalid run range: {token}")
            run_ids.update(range(start_i, end_i + 1))
        else:
            run_ids.add(int(token))
    return sorted(run_ids)


def mode_run_ids(mode: str) -> List[int]:
    if mode == "used":
        return sorted(dict.fromkeys(GEOPT_DRIVAERML_RUNS[:100] + GEOPT_DRIVAERML_RUNS[-20:]))
    if mode == "loader":
        return sorted(dict.fromkeys(GEOPT_DRIVAERML_RUNS))
    raise ValueError(f"Unsupported mode: {mode}")


def first_chunk(arr: np.ndarray, chunks: int) -> np.ndarray:
    stop = int(np.ceil(arr.shape[0] / float(chunks)))
    return arr[:stop]


def select_part0(arr: np.ndarray, chunks: int, mode: str) -> np.ndarray:
    if mode == "full":
        return arr
    if mode == "first_chunk":
        return first_chunk(arr, chunks)
    raise ValueError(f"Unsupported part0_mode: {mode}")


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
        raise FileNotFoundError(f"No volume parts found: {run_dir}/volume_{run_id}.vtu.*.part")

    last_part = part_paths[-1]
    if last_part.stat().st_size == PART_SPLIT_SIZE:
        suffix_match = re.search(r"\.vtu\.(\d+)\.part$", last_part.name)
        next_part = ""
        if suffix_match:
            next_part = str(run_dir / f"volume_{run_id}.vtu.{int(suffix_match.group(1)) + 1:02d}.part")
        raise FileNotFoundError(
            f"Last local part is exactly 25GiB, so run_{run_id} is probably truncated. "
            f"Download missing next part: {next_part}"
        )

    if volume_path.exists() and volume_path.stat().st_size > 0:
        expected_size = sum(path.stat().st_size for path in part_paths)
        if volume_path.stat().st_size == expected_size:
            return volume_path, False
        volume_path.unlink()

    tmp_path = run_dir / f"volume_{run_id}.vtu.tmp"
    print(f"[Join] run_{run_id}: {len(part_paths)} parts -> {volume_path}", flush=True)
    with open(tmp_path, "wb") as dst:
        for part_path in part_paths:
            with open(part_path, "rb") as src:
                shutil.copyfileobj(src, dst, length=64 * 1024 * 1024)
    os.replace(tmp_path, volume_path)
    return volume_path, True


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
    raise KeyError(
        f"Cannot find {list(candidates)}. "
        f"point_data={list(ds.point_data.keys())}, cell_data={list(ds.cell_data.keys())}"
    )


def surface_part0(
        surf: pv.DataSet,
        pressure_fields: Sequence[str],
        normal_fields: Sequence[str],
        part0_mode: str,
):
    p_name, p_location = locate_array(surf, pressure_fields, prefer="point")
    if p_location == "cell":
        surf = surf.cell_data_to_point_data(pass_cell_data=True)
    p = np.asarray(surf.point_data[p_name])
    if p.ndim > 1:
        p = p[:, 0]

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
        select_part0(points, 20, part0_mode),
        select_part0(normals[:, :3], 20, part0_mode),
        select_part0(p, 20, part0_mode),
    )


def volume_part0(
        volume: pv.DataSet,
        pressure_fields: Sequence[str],
        velocity_fields: Sequence[str],
        part0_mode: str,
):
    p_name, p_location = locate_array(volume, pressure_fields, prefer="cell")
    u_name, u_location = locate_array(volume, velocity_fields, prefer="cell")
    if p_location == "point" or u_location == "point":
        volume = volume.point_data_to_cell_data(pass_point_data=True)

    centers = np.asarray(volume.cell_centers().points)
    p = np.asarray(volume.cell_data[p_name])
    u = np.asarray(volume.cell_data[u_name])
    if p.ndim > 1:
        p = p[:, 0]
    if u.ndim == 1:
        raise ValueError(f"Velocity field {u_name!r} is scalar; expected vector field.")
    return (
        select_part0(centers, 400, part0_mode),
        select_part0(p, 400, part0_mode),
        select_part0(u[:, :3], 400, part0_mode),
    )


def process_run(args, run_id: int) -> None:
    surface_dir = Path(args.surface_root) / f"run_{run_id}"
    volume_dir = Path(args.volume_root) / f"run_{run_id}"
    required = [
        surface_dir / f"boundary_{run_id}_points_part0.npy",
        surface_dir / f"boundary_{run_id}_normals_part0.npy",
        surface_dir / f"boundary_{run_id}_pMeanTrim_part0.npy",
        volume_dir / f"run_{run_id}_cell_centers_part0.npy",
        volume_dir / f"run_{run_id}_pMeanTrim_part0.npy",
        volume_dir / f"run_{run_id}_UMeanTrim_part0.npy",
    ]
    if not args.overwrite and all(path.exists() for path in required):
        print(f"[Skip existing part0] run_{run_id}", flush=True)
        return

    surface_dir.mkdir(parents=True, exist_ok=True)
    volume_dir.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(args.dtype)
    raw_run_dir = Path(args.raw_root) / f"run_{run_id}"

    print(f"[Surface part0] run_{run_id}", flush=True)
    surf = read_mesh(raw_run_dir / f"boundary_{run_id}.vtp")
    points, normals, p = surface_part0(
        surf,
        pressure_fields=parse_tokens(args.pressure_fields),
        normal_fields=parse_tokens(args.normal_fields),
        part0_mode=args.part0_mode,
    )
    np.save(surface_dir / f"boundary_{run_id}_points_part0.npy", points.astype(dtype, copy=False))
    np.save(surface_dir / f"boundary_{run_id}_normals_part0.npy", normals.astype(dtype, copy=False))
    np.save(surface_dir / f"boundary_{run_id}_pMeanTrim_part0.npy", p.astype(dtype, copy=False))
    del surf, points, normals, p
    gc.collect()

    volume_path, created_volume = join_volume_parts(raw_run_dir, run_id)
    try:
        print(f"[Volume part0] run_{run_id}", flush=True)
        volume = read_mesh(volume_path)
        centers, p, u = volume_part0(
            volume,
            pressure_fields=parse_tokens(args.pressure_fields),
            velocity_fields=parse_tokens(args.velocity_fields),
            part0_mode=args.part0_mode,
        )
        np.save(volume_dir / f"run_{run_id}_cell_centers_part0.npy", centers.astype(dtype, copy=False))
        np.save(volume_dir / f"run_{run_id}_pMeanTrim_part0.npy", p.astype(dtype, copy=False))
        np.save(volume_dir / f"run_{run_id}_UMeanTrim_part0.npy", u.astype(dtype, copy=False))
        del volume, centers, p, u
        gc.collect()
    finally:
        if created_volume and not args.keep_joined_volume and volume_path.exists():
            volume_path.unlink()
            print(f"[Delete joined volume] {volume_path}", flush=True)

    print(f"[OK part0] run_{run_id}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Raw DrivAerML -> Surface_data/Volume_data part0")
    parser.add_argument("--raw_root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--surface_root", type=str, default=os.path.join(DEFAULT_DATA_ROOT, "Surface_data"))
    parser.add_argument("--volume_root", type=str, default=os.path.join(DEFAULT_DATA_ROOT, "Volume_data"))
    parser.add_argument("--mode", choices=["used", "loader"], default="loader")
    parser.add_argument("--run_ids", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep_joined_volume", action="store_true")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument(
        "--part0_mode",
        choices=["full", "first_chunk"],
        default="full",
        help="Write full raw arrays as part0, or only the first README-style chunk.",
    )
    parser.add_argument("--pressure_fields", type=str, default="pMeanTrim,pMean,CpMeanTrim,p,pressure,Pressure")
    parser.add_argument("--velocity_fields", type=str, default="UMeanTrim,UMean,U,velocity,Velocity")
    parser.add_argument("--normal_fields", type=str, default="Normals,normals,normal,Normal")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    run_ids = parse_run_ids(args.run_ids) if args.run_ids else mode_run_ids(args.mode)
    print(f"raw_root     : {args.raw_root}")
    print(f"surface_root : {args.surface_root}")
    print(f"volume_root  : {args.volume_root}")
    print(f"run_count    : {len(run_ids)}")
    print("run_ids      :", ",".join(map(str, run_ids)))
    for run_id in run_ids:
        process_run(args, run_id)


if __name__ == "__main__":
    main()
