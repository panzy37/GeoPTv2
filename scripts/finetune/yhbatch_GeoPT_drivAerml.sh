#!/bin/bash
set -euo pipefail

# Submit with:
#   REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/finetune/yhbatch_GeoPT_drivAerml.sh
#
# Common overrides:
#   EPOCHS=5 REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/finetune/yhbatch_GeoPT_drivAerml.sh
#   DATA_PATH=/path/to/drivAerml_npys REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/finetune/yhbatch_GeoPT_drivAerml.sh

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
    if [[ -n "${candidate}" && -f "${candidate}/run.py" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

REPO_ROOT="$(find_repo_root || true)"
if [[ -z "${REPO_ROOT}" ]]; then
  echo "Cannot find GeoPT repo root."
  echo "Submit with REPO_ROOT=/absolute/path/to/GeoPT."
  exit 1
fi
cd "${REPO_ROOT}"

DATA_ROOT="${DATA_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data}"
DATA_PATH="${DATA_PATH:-${DATA_ROOT}/drivAerml_npys_official}"
LOG_DIR="${LOG_DIR:-${DATA_ROOT}/logs}"
PYTHON_BIN="${PYTHON_BIN:-/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/env/bin/python}"

GPU="${GPU:-0}"
NTRAIN="${NTRAIN:-100}"
NTEST="${NTEST:-20}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SAVE_NAME="${SAVE_NAME:-drivAerml_geopt_transolver_new_data}"
FINETUNE_NAME="${FINETUNE_NAME:-GeoPT_8layers}"
export DATA_PATH NTRAIN NTEST
export DRIVAER_REQUIRE_VOLUME="${DRIVAER_REQUIRE_VOLUME:-1}"

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_drivaerml_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "repo      : $(pwd)"
echo "python    : ${PYTHON_BIN}"
echo "data_path : ${DATA_PATH}"
echo "gpu       : ${GPU}"
echo "epochs    : ${EPOCHS}"
echo "log_file  : ${LOG_FILE}"
echo

"${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path
import numpy as np

data_path = Path(os.environ["DATA_PATH"])
ntrain = int(os.environ["NTRAIN"])
ntest = int(os.environ["NTEST"])
runs = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
    39, 40, 41, 42, 43, 46, 47, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 59,
    61, 62, 63, 65, 66, 68, 69, 74, 75, 76, 77, 78, 85, 86, 87, 88, 89, 90,
    91, 92, 93, 101, 102, 103, 104, 44, 134, 135, 136, 137, 138, 139, 140,
    141, 142, 143, 145, 146, 149, 150, 151, 152, 153, 154, 155, 156, 106,
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    122, 123, 124, 125, 127, 128, 129, 130, 131, 132,
]
selected = runs[:ntrain] + runs[-ntest:]
missing = [i for i in selected if not (data_path / f"x_{i}.npy").exists() or not (data_path / f"y_{i}.npy").exists()]
if missing:
    raise SystemExit(f"Missing preprocessed files for runs: {missing[:20]}{'...' if len(missing) > 20 else ''}")

x = np.load(data_path / f"x_{selected[0]}.npy", mmap_mode="r")
y = np.load(data_path / f"y_{selected[0]}.npy", mmap_mode="r")
print(f"data check ok: {len(selected)} runs, first run={selected[0]}, x={x.shape}, y={y.shape}")
if x.shape[-1] != 7 or y.shape[-1] != 4:
    raise SystemExit(f"Unexpected feature shape: x={x.shape}, y={y.shape}")

too_small = []
bad_shape = []
no_volume = []
zero_volume_velocity = []
for run_id in selected:
    xi = np.load(data_path / f"x_{run_id}.npy", mmap_mode="r")
    yi = np.load(data_path / f"y_{run_id}.npy", mmap_mode="r")
    if xi.shape[0] < 70000:
        too_small.append((run_id, xi.shape[0]))
    if xi.shape[-1] != 7 or yi.shape[-1] != 4 or xi.shape[0] != yi.shape[0]:
        bad_shape.append((run_id, xi.shape, yi.shape))
        continue
    sdf = np.asarray(xi[:, 3])
    surface = np.abs(sdf) <= 1e-12
    if int((~surface).sum()) == 0:
        no_volume.append(run_id)
    elif float(np.max(np.abs(np.asarray(yi[~surface, 1:4])))) <= 1e-12:
        zero_volume_velocity.append(run_id)
if too_small:
    raise SystemExit(f"Runs with fewer than 70000 points: {too_small[:20]}{'...' if len(too_small) > 20 else ''}")
if bad_shape:
    raise SystemExit(f"Runs with bad shapes: {bad_shape[:10]}{'...' if len(bad_shape) > 10 else ''}")
if no_volume and os.environ.get("DRIVAER_REQUIRE_VOLUME", "0") == "1":
    raise SystemExit(
        f"Runs with no volume points (x[:,3] is all zero): {no_volume[:20]}"
        f"{'...' if len(no_volume) > 20 else ''}. Re-run DrivAerML_process.py with sample_mode=stratified."
    )
if zero_volume_velocity and os.environ.get("DRIVAER_REQUIRE_VOLUME", "0") == "1":
    raise SystemExit(
        f"Runs whose volume velocity labels are all zero: {zero_volume_velocity[:20]}"
        f"{'...' if len(zero_volume_velocity) > 20 else ''}."
    )
if no_volume:
    print(
        f"paper-compatible surface-only runs detected: {no_volume[:20]}"
        f"{'...' if len(no_volume) > 20 else ''}"
    )
if zero_volume_velocity:
    print(
        f"runs with zero volume velocity labels: {zero_volume_velocity[:20]}"
        f"{'...' if len(zero_volume_velocity) > 20 else ''}"
    )
PY

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" run.py \
  --gpu "${GPU}" \
  --data_path "${DATA_PATH}" \
  --loader DrivAerML \
  --task GeoPT_finetune \
  --dynamics drivAerml \
  --ntrain "${NTRAIN}" \
  --ntest "${NTEST}" \
  --space_dim 3 \
  --fun_dim 11 \
  --out_dim 4 \
  --normalize 1 \
  --drivaer_require_volume "${DRIVAER_REQUIRE_VOLUME}" \
  --model Transolver \
  --n_hidden 256 \
  --n_heads 8 \
  --n_layers 8 \
  --mlp_ratio 2 \
  --slice_num 32 \
  --batch-size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --eval 0 \
  --save_name "${SAVE_NAME}" \
  --finetune 1 \
  --finetune_name "${FINETUNE_NAME}"
