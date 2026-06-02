#!/bin/bash
set -euo pipefail

# Submit with:
#   REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/finetune/GeoPT_drivAerml_patchspectral.sh
#
# Common overrides:
#   EPOCHS=5 REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/finetune/GeoPT_drivAerml_patchspectral.sh
#   DATA_PATH=/path/to/drivAerml_npys_official REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/finetune/GeoPT_drivAerml_patchspectral.sh

find_repo_root() {
  local candidates=(
    "${REPO_ROOT:-}"
    "${SLURM_SUBMIT_DIR:-}"
    "${YH_SUBMIT_DIR:-}"
    "${PBS_O_WORKDIR:-}"
    "${LS_SUBCWD:-}"
    "${PWD:-}"
    "/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT"
    "/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/GeoPT"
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
LR="${LR:-1e-3}"
BACKBONE_LR_SCALE="${BACKBONE_LR_SCALE:-1.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
SAVE_NAME="${SAVE_NAME:-drivAerml_geopt_8layers_patchspectral_hidden_gated}"
FINETUNE_NAME="${FINETUNE_NAME:-GeoPT_8layers}"

PATCH_OUTPUT_MODE="${PATCH_OUTPUT_MODE:-hidden}"
PATCH_FEATURE_MODE="${PATCH_FEATURE_MODE:-basic}"
PATCH_TRANSFORM="${PATCH_TRANSFORM:-auto}"
PATCH_LOW_FREQ_MODES="${PATCH_LOW_FREQ_MODES:-8}"
PATCH_LAYERS="${PATCH_LAYERS:-4,6}"
PATCH_K="${PATCH_K:-16}"
PATCH_Q_DIM="${PATCH_Q_DIM:-9}"
PATCH_HIDDEN="${PATCH_HIDDEN:-64}"
PATCH_Z_DIM="${PATCH_Z_DIM:-64}"
PATCH_KNN_CHUNK="${PATCH_KNN_CHUNK:-512}"
PATCH_CANDIDATE_SIZE="${PATCH_CANDIDATE_SIZE:-4096}"
PATCH_USE_GATE="${PATCH_USE_GATE:-1}"
PATCH_GATE_HIDDEN="${PATCH_GATE_HIDDEN:-64}"
PATCH_GATE_INIT="${PATCH_GATE_INIT:-0.1}"
PATCH_FREQ_MIXER="${PATCH_FREQ_MIXER:-mlp}"
PATCH_FREQ_MIXER_KERNEL="${PATCH_FREQ_MIXER_KERNEL:-3}"
PATCH_USE_COEFF_STATS="${PATCH_USE_COEFF_STATS:-0}"
LAMBDA_PATCH_SPECTRAL="${LAMBDA_PATCH_SPECTRAL:-1e-4}"

USE_DRIVAER_SPLIT_LOSS="${USE_DRIVAER_SPLIT_LOSS:-0}"
DRIVAER_PRESSURE_LOSS_WEIGHT="${DRIVAER_PRESSURE_LOSS_WEIGHT:-1.0}"
DRIVAER_VELOCITY_LOSS_WEIGHT="${DRIVAER_VELOCITY_LOSS_WEIGHT:-1.0}"
DRIVAER_WAKE_LOSS_WEIGHT="${DRIVAER_WAKE_LOSS_WEIGHT:-0.0}"
DRIVAER_WAKE_X_NORM_THRESHOLD="${DRIVAER_WAKE_X_NORM_THRESHOLD:-0.6}"
DRIVAER_SPLIT_SURFACE_EPS="${DRIVAER_SPLIT_SURFACE_EPS:-1e-6}"
DRIVAER_REQUIRE_VOLUME="${DRIVAER_REQUIRE_VOLUME:-1}"

export DATA_PATH NTRAIN NTEST
export USE_DRIVAER_SPLIT_LOSS DRIVAER_REQUIRE_VOLUME

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_drivaerml_patchspectral_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "repo      : $(pwd)"
echo "python    : ${PYTHON_BIN}"
echo "data_path : ${DATA_PATH}"
echo "gpu       : ${GPU}"
echo "epochs    : ${EPOCHS}"
echo "lr        : ${LR}"
echo "split_loss: ${USE_DRIVAER_SPLIT_LOSS}"
echo "require_vol: ${DRIVAER_REQUIRE_VOLUME}"
echo "patch_mode: ${PATCH_OUTPUT_MODE}"
echo "patch_feat: ${PATCH_FEATURE_MODE}"
echo "patch_gate: ${PATCH_USE_GATE}"
echo "freq_mixer: ${PATCH_FREQ_MIXER}"
echo "coeffstats: ${PATCH_USE_COEFF_STATS}"
echo "wake_loss : ${DRIVAER_WAKE_LOSS_WEIGHT}"
echo "save_name : ${SAVE_NAME}"
echo "log_file  : ${LOG_FILE}"
echo

if ! grep -q "use_patch_spectral_adapter" run.py; then
  echo "This repo does not contain patch spectral CLI arguments."
  echo "Please sync run.py, exp/GeoPT_finetune.py, and layers/patch_spectral_adapter.py."
  exit 1
fi
if ! grep -q "use_drivaer_split_loss" run.py; then
  echo "This repo does not contain DrivAerML split-loss CLI arguments."
  echo "Please sync the current run.py and exp/GeoPT_finetune.py to the cluster repo."
  exit 1
fi
if ! grep -q "patch_spectral_freq_mixer" run.py; then
  echo "This repo does not contain the frequency mixer patch spectral CLI arguments."
  echo "Please sync the current run.py, exp/GeoPT_finetune.py, and layers/patch_spectral_adapter.py."
  exit 1
fi
if [[ ! -f layers/patch_spectral_adapter.py ]]; then
  echo "Missing layers/patch_spectral_adapter.py."
  echo "Please sync the patch spectral implementation to the cluster repo."
  exit 1
fi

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
if ntrain + ntest > len(runs):
    raise SystemExit(f"ntrain+ntest={ntrain + ntest} exceeds configured runs={len(runs)}")

selected = runs[:ntrain] + (runs[-ntest:] if ntest > 0 else [])
missing = [
    run_id
    for run_id in selected
    if not (data_path / f"x_{run_id}.npy").exists()
    or not (data_path / f"y_{run_id}.npy").exists()
]
if missing:
    raise SystemExit(f"Missing preprocessed files for runs: {missing[:20]}{'...' if len(missing) > 20 else ''}")

too_small = []
bad_shape = []
no_volume = []
zero_volume_velocity = []
for run_id in selected:
    x = np.load(data_path / f"x_{run_id}.npy", mmap_mode="r")
    y = np.load(data_path / f"y_{run_id}.npy", mmap_mode="r")
    if x.shape[0] < 70000:
        too_small.append((run_id, x.shape[0]))
    if x.shape[-1] != 7 or y.shape[-1] != 4 or x.shape[0] != y.shape[0]:
        bad_shape.append((run_id, x.shape, y.shape))
        continue
    sdf = np.asarray(x[:, 3])
    surface = np.abs(sdf) <= 1e-12
    volume_count = int((~surface).sum())
    if volume_count == 0:
        no_volume.append(run_id)
        continue
    vel_abs_max = float(np.max(np.abs(np.asarray(y[~surface, 1:4]))))
    if vel_abs_max <= 1e-12:
        zero_volume_velocity.append(run_id)

if too_small:
    raise SystemExit(f"Runs with fewer than 70000 points: {too_small[:20]}{'...' if len(too_small) > 20 else ''}")
if bad_shape:
    raise SystemExit(f"Runs with bad shapes: {bad_shape[:10]}{'...' if len(bad_shape) > 10 else ''}")
if no_volume and os.environ.get("DRIVAER_REQUIRE_VOLUME", "1") == "1":
    raise SystemExit(
        f"Runs with no volume points: {no_volume[:20]}{'...' if len(no_volume) > 20 else ''}. "
        "Re-run preprocessing with SAMPLE_MODE=stratified."
    )
if zero_volume_velocity and os.environ.get("DRIVAER_REQUIRE_VOLUME", "1") == "1":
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

first = selected[0]
x0 = np.load(data_path / f"x_{first}.npy", mmap_mode="r")
y0 = np.load(data_path / f"y_{first}.npy", mmap_mode="r")
surface0 = np.abs(np.asarray(x0[:, 3])) <= 1e-12
print(
    f"data check ok: {len(selected)} runs, first run={first}, "
    f"x={x0.shape}, y={y0.shape}, surface={int(surface0.sum())}, volume={int((~surface0).sum())}"
)
PY

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" run.py \
  --gpu "${GPU}" \
  --data_path "${DATA_PATH}" \
  --loader DrivAerML \
  --task GeoPT_finetune \
  --dynamics drivAerml \
  --seed 42 \
  --prompt_mode manual \
  --use_condition_adapter 0 \
  --use_patch_spectral_adapter 1 \
  --patch_spectral_train_mode joint_finetune \
  --patch_spectral_output_mode "${PATCH_OUTPUT_MODE}" \
  --patch_spectral_feature_mode "${PATCH_FEATURE_MODE}" \
  --patch_spectral_use_gate "${PATCH_USE_GATE}" \
  --patch_spectral_gate_hidden "${PATCH_GATE_HIDDEN}" \
  --patch_spectral_gate_init "${PATCH_GATE_INIT}" \
  --patch_spectral_freq_mixer "${PATCH_FREQ_MIXER}" \
  --patch_spectral_freq_mixer_kernel "${PATCH_FREQ_MIXER_KERNEL}" \
  --patch_spectral_use_coeff_stats "${PATCH_USE_COEFF_STATS}" \
  --patch_spectral_transform "${PATCH_TRANSFORM}" \
  --patch_spectral_low_freq_modes "${PATCH_LOW_FREQ_MODES}" \
  --patch_spectral_layers "${PATCH_LAYERS}" \
  --patch_spectral_k "${PATCH_K}" \
  --patch_spectral_q_dim "${PATCH_Q_DIM}" \
  --patch_spectral_hidden "${PATCH_HIDDEN}" \
  --patch_spectral_z_dim "${PATCH_Z_DIM}" \
  --patch_spectral_knn_chunk "${PATCH_KNN_CHUNK}" \
  --patch_spectral_candidate_size "${PATCH_CANDIDATE_SIZE}" \
  --patch_spectral_surface_eps 1e-6 \
  --lambda_patch_spectral "${LAMBDA_PATCH_SPECTRAL}" \
  --use_drivaer_split_loss "${USE_DRIVAER_SPLIT_LOSS}" \
  --drivaer_pressure_loss_weight "${DRIVAER_PRESSURE_LOSS_WEIGHT}" \
  --drivaer_velocity_loss_weight "${DRIVAER_VELOCITY_LOSS_WEIGHT}" \
  --drivaer_wake_loss_weight "${DRIVAER_WAKE_LOSS_WEIGHT}" \
  --drivaer_wake_x_norm_threshold "${DRIVAER_WAKE_X_NORM_THRESHOLD}" \
  --drivaer_split_surface_eps "${DRIVAER_SPLIT_SURFACE_EPS}" \
  --drivaer_require_volume "${DRIVAER_REQUIRE_VOLUME}" \
  --geotype unstructured \
  --space_dim 3 \
  --fun_dim 11 \
  --out_dim 4 \
  --normalize 1 \
  --model Transolver \
  --n_hidden 256 \
  --n_heads 8 \
  --n_layers 8 \
  --mlp_ratio 2 \
  --slice_num 32 \
  --ntrain "${NTRAIN}" \
  --ntest "${NTEST}" \
  --batch-size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --backbone_lr_scale "${BACKBONE_LR_SCALE}" \
  --max_grad_norm "${MAX_GRAD_NORM}" \
  --eval 0 \
  --save_name "${SAVE_NAME}" \
  --finetune 1 \
  --finetune_name "${FINETUNE_NAME}"
