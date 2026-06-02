#!/bin/bash
set -euo pipefail

# Paper-compatible DrivAerML preprocessing:
#   raw run_i/*.vtp + *.vtu.*.part
#   -> Surface_data/Volume_data part0 npys
#   -> DrivAerML_process.py
#   -> drivAerml_npys_official/x_i.npy,y_i.npy
#
# Submit:
#   REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/data/yhbatch_preprocess_drivaerml_official_127runs.sh
#
# Quick test:
#   RUN_IDS=1 REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/data/yhbatch_preprocess_drivaerml_official_127runs.sh

find_repo_root() {
  local candidates=(
    "${REPO_ROOT:-}"
    "${SLURM_SUBMIT_DIR:-}"
    "${YH_SUBMIT_DIR:-}"
    "${PBS_O_WORKDIR:-}"
    "${LS_SUBCWD:-}"
    "${PWD:-}"
    "/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/GeoPT"
    "/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT"
  )
  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -n "${candidate}" && -f "${candidate}/data_preprocess/DrivAerML_process.py" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

REPO_ROOT="$(find_repo_root || true)"
if [[ -z "${REPO_ROOT}" ]]; then
  echo "Cannot find GeoPT repo root. Submit with REPO_ROOT=/absolute/path/to/GeoPT."
  exit 1
fi
cd "${REPO_ROOT}"

DATA_ROOT="${DATA_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data}"
RAW_ROOT="${RAW_ROOT:-${DATA_ROOT}}"
SURFACE_ROOT="${SURFACE_ROOT:-${DATA_ROOT}/Surface_data}"
VOLUME_ROOT="${VOLUME_ROOT:-${DATA_ROOT}/Volume_data}"
OUTDIR="${OUTDIR:-${DATA_ROOT}/drivAerml_npys_official}"
LOG_DIR="${LOG_DIR:-${DATA_ROOT}/logs}"
PYTHON_BIN="${PYTHON_BIN:-/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/env/bin/python}"

MODE="${MODE:-loader}"
MAX_RUNS="${MAX_RUNS:-156}"
SURF_STEP="${SURF_STEP:-10}"
VOL_STEP="${VOL_STEP:-8}"
KEEP_LAST_N="${KEEP_LAST_N:-70000}"
SAMPLE_MODE="${SAMPLE_MODE:-stratified}"
SURFACE_FRACTION="${SURFACE_FRACTION:-0.6}"
SEED="${SEED:-0}"
DTYPE="${DTYPE:-float32}"
PART0_MODE="${PART0_MODE:-full}"
REQUIRE_VOLUME="${REQUIRE_VOLUME:-1}"
OVERWRITE_PART0="${OVERWRITE_PART0:-0}"
SKIP_EXISTING_XY="${SKIP_EXISTING_XY:-0}"
KEEP_JOINED_VOLUME="${KEEP_JOINED_VOLUME:-0}"

mkdir -p "${LOG_DIR}" "${OUTDIR}"
LOG_FILE="${LOG_DIR}/preprocess_drivaerml_official_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "repo         : $(pwd)"
echo "python       : ${PYTHON_BIN}"
echo "raw_root     : ${RAW_ROOT}"
echo "surface_root : ${SURFACE_ROOT}"
echo "volume_root  : ${VOLUME_ROOT}"
echo "output_dir   : ${OUTDIR}"
echo "mode         : ${MODE}"
echo "part0_mode   : ${PART0_MODE}"
echo "overwrite_p0 : ${OVERWRITE_PART0}"
echo "skip_xy      : ${SKIP_EXISTING_XY}"
echo "sample_mode  : ${SAMPLE_MODE}"
echo "surf_fraction: ${SURFACE_FRACTION}"
echo "require_vol  : ${REQUIRE_VOLUME}"
echo "run_ids      : ${RUN_IDS:-}"
echo "log_file     : ${LOG_FILE}"
echo

PART0_ARGS=(
  data_preprocess/DrivAerML_raw_to_part0.py
  --raw_root "${RAW_ROOT}"
  --surface_root "${SURFACE_ROOT}"
  --volume_root "${VOLUME_ROOT}"
  --mode "${MODE}"
  --dtype "${DTYPE}"
  --part0_mode "${PART0_MODE}"
)
if [[ -n "${RUN_IDS:-}" ]]; then
  PART0_ARGS+=(--run_ids "${RUN_IDS}")
fi
if [[ "${OVERWRITE_PART0}" == "1" ]]; then
  PART0_ARGS+=(--overwrite)
fi
if [[ "${KEEP_JOINED_VOLUME}" == "1" ]]; then
  PART0_ARGS+=(--keep_joined_volume)
fi

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" "${PART0_ARGS[@]}"

PROCESS_ARGS=(
  data_preprocess/DrivAerML_process.py
  --surf_root "${SURFACE_ROOT}"
  --vol_root "${VOLUME_ROOT}"
  --output_dir "${OUTDIR}"
  --max_runs "${MAX_RUNS}"
  --surf_step "${SURF_STEP}"
  --vol_step "${VOL_STEP}"
  --keep_last_n "${KEEP_LAST_N}"
  --sample_mode "${SAMPLE_MODE}"
  --surface_fraction "${SURFACE_FRACTION}"
  --seed "${SEED}"
  --dtype "${DTYPE}"
)

if [[ "${SKIP_EXISTING_XY}" == "1" ]]; then
  PROCESS_ARGS+=(--skip_existing)
fi
if [[ -n "${RUN_IDS:-}" ]]; then
  PROCESS_ARGS+=(--run_ids "${RUN_IDS}")
fi

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" "${PROCESS_ARGS[@]}"

OUTDIR="${OUTDIR}" RUN_IDS="${RUN_IDS:-}" REQUIRE_VOLUME="${REQUIRE_VOLUME}" PYTHONUNBUFFERED=1 "${PYTHON_BIN}" - <<'PY'
import os
import re
from pathlib import Path

import numpy as np


def parse_run_ids(spec):
    spec = (spec or "").strip()
    if not spec:
        return None
    values = set()
    for token in spec.replace(",", " ").split():
        if "-" in token:
            start, end = token.split("-", 1)
            values.update(range(int(start), int(end) + 1))
        else:
            values.add(int(token))
    return sorted(values)


outdir = Path(os.environ["OUTDIR"])
require_volume = os.environ.get("REQUIRE_VOLUME", "0") == "1"
run_ids = parse_run_ids(os.environ.get("RUN_IDS", ""))
if run_ids is None:
    run_ids = sorted(
        int(re.search(r"x_(\d+)\.npy$", path.name).group(1))
        for path in outdir.glob("x_*.npy")
        if re.search(r"x_(\d+)\.npy$", path.name)
    )

bad = []
for run_id in run_ids:
    x_path = outdir / f"x_{run_id}.npy"
    y_path = outdir / f"y_{run_id}.npy"
    if not x_path.exists() or not y_path.exists():
        bad.append(f"run_{run_id}: missing x/y")
        continue
    x = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    if x.shape[0] != y.shape[0] or x.shape[-1] != 7 or y.shape[-1] != 4:
        bad.append(f"run_{run_id}: bad shape x={x.shape} y={y.shape}")
        continue
    sdf = np.asarray(x[:, 3])
    surface = np.abs(sdf) <= 1e-12
    volume_count = int((~surface).sum())
    surface_count = int(surface.sum())
    if volume_count == 0:
        if not require_volume:
            print(f"[Check] run_{run_id}: points={x.shape[0]} surface={surface_count} volume=0")
            continue
        bad.append(f"run_{run_id}: no volume points, surface={surface_count}")
        continue
    vel_abs_max = float(np.max(np.abs(np.asarray(y[~surface, 1:4]))))
    if vel_abs_max <= 1e-12 and require_volume:
        bad.append(f"run_{run_id}: volume velocity is all zero")
        continue
    print(
        f"[Check] run_{run_id}: points={x.shape[0]} "
        f"surface={surface_count} volume={volume_count} vel_abs_max={vel_abs_max:.6g}"
    )

if bad:
    raise SystemExit("Bad DrivAerML npy outputs:\n  " + "\n  ".join(bad[:50]))
print(f"[Check] DrivAerML npy outputs ok: {len(run_ids)} runs")
PY
