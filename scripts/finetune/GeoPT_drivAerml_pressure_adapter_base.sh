#!/bin/bash
set -euo pipefail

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
  echo "Cannot find GeoPT repo root. Set REPO_ROOT=/absolute/path/to/GeoPT."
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
SAVE_NAME="${SAVE_NAME:-drivAerml_pressure_adapter}"
FINETUNE_NAME="${FINETUNE_NAME:-GeoPT_8layers}"
INIT_CHECKPOINT_NAME="${INIT_CHECKPOINT_NAME:-}"

USE_CASE_TOKEN="${USE_CASE_TOKEN:-0}"
USE_RESIDUAL="${USE_RESIDUAL:-0}"
USE_VELOCITY="${USE_VELOCITY:-0}"
HEAD_MODE="${HEAD_MODE:-shared}"
DETACH_BASELINE="${DETACH_BASELINE:-0}"
ADAPTER_HIDDEN="${ADAPTER_HIDDEN:-64}"
CASE_DIM="${CASE_DIM:-64}"
SCALE_MAX="${SCALE_MAX:-0.01}"
BIAS_SCALE="${BIAS_SCALE:-10.0}"
SURFACE_GAMMA="${SURFACE_GAMMA:-0.05}"
VOLUME_GAMMA="${VOLUME_GAMMA:-0.10}"
VELOCITY_GAMMA="${VELOCITY_GAMMA:-0.05}"
PRESSURE_SCALE="${PRESSURE_SCALE:-500.0}"
RESIDUAL_SCALE="${RESIDUAL_SCALE:-100.0}"
VELOCITY_SCALE="${VELOCITY_SCALE:-20.0}"
NEAR_SDF_THRESHOLD="${NEAR_SDF_THRESHOLD:-0.35}"
SDF_SCALE="${SDF_SCALE:-0.006}"
SDF95="${SDF95:-0.429}"
LOCAL_STAT_MODE="${LOCAL_STAT_MODE:-region}"
LOCAL_STAT_K="${LOCAL_STAT_K:-16}"
LOCAL_STAT_CANDIDATE_SIZE="${LOCAL_STAT_CANDIDATE_SIZE:-4096}"
LOCAL_STAT_CHUNK="${LOCAL_STAT_CHUNK:-512}"
LAMBDA_ADAPTER="${LAMBDA_ADAPTER:-1e-4}"

USE_DRIVAER_SPLIT_LOSS="${USE_DRIVAER_SPLIT_LOSS:-1}"
USE_DRIVAER_MIXED_LOSS="${USE_DRIVAER_MIXED_LOSS:-0}"
DRIVAER_FULL_LOSS_WEIGHT="${DRIVAER_FULL_LOSS_WEIGHT:-1.0}"
DRIVAER_PRESSURE_LOSS_WEIGHT="${DRIVAER_PRESSURE_LOSS_WEIGHT:-1.0}"
DRIVAER_SURFACE_PRESSURE_LOSS_WEIGHT="${DRIVAER_SURFACE_PRESSURE_LOSS_WEIGHT:-0.0}"
DRIVAER_VOLUME_PRESSURE_LOSS_WEIGHT="${DRIVAER_VOLUME_PRESSURE_LOSS_WEIGHT:-0.0}"
DRIVAER_VELOCITY_LOSS_WEIGHT="${DRIVAER_VELOCITY_LOSS_WEIGHT:-0.0}"
DRIVAER_WAKE_LOSS_WEIGHT="${DRIVAER_WAKE_LOSS_WEIGHT:-0.0}"
DRIVAER_WAKE_X_NORM_THRESHOLD="${DRIVAER_WAKE_X_NORM_THRESHOLD:-0.62}"
DRIVAER_SPLIT_SURFACE_EPS="${DRIVAER_SPLIT_SURFACE_EPS:-1e-6}"
DRIVAER_REQUIRE_VOLUME="${DRIVAER_REQUIRE_VOLUME:-1}"

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_${SAVE_NAME}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "repo        : $(pwd)"
echo "python      : ${PYTHON_BIN}"
echo "data_path   : ${DATA_PATH}"
echo "gpu         : ${GPU}"
echo "save_name   : ${SAVE_NAME}"
echo "epochs/lr   : ${EPOCHS} / ${LR}"
echo "adapter     : case=${USE_CASE_TOKEN} residual=${USE_RESIDUAL} velocity=${USE_VELOCITY} head=${HEAD_MODE}"
echo "local stat  : mode=${LOCAL_STAT_MODE} k=${LOCAL_STAT_K} candidate=${LOCAL_STAT_CANDIDATE_SIZE}"
echo "detach/base : ${DETACH_BASELINE} / backbone_lr_scale=${BACKBONE_LR_SCALE}"
echo "split loss  : enabled=${USE_DRIVAER_SPLIT_LOSS} mixed=${USE_DRIVAER_MIXED_LOSS} full=${DRIVAER_FULL_LOSS_WEIGHT}"
echo "split weight: p=${DRIVAER_PRESSURE_LOSS_WEIGHT} ps=${DRIVAER_SURFACE_PRESSURE_LOSS_WEIGHT} pv=${DRIVAER_VOLUME_PRESSURE_LOSS_WEIGHT} u=${DRIVAER_VELOCITY_LOSS_WEIGHT} wake=${DRIVAER_WAKE_LOSS_WEIGHT}"
echo "log_file    : ${LOG_FILE}"
echo

if ! grep -q "use_drivaer_pressure_adapter" run.py; then
  echo "This repo does not contain the DrivAer pressure adapter CLI arguments."
  echo "Please sync run.py, exp/GeoPT_finetune.py, and layers/drivaer_pressure_adapter.py."
  exit 1
fi
if [[ ! -f "${DATA_PATH}/x_1.npy" ]]; then
  echo "Cannot find DrivAerML npy files under DATA_PATH=${DATA_PATH}."
  exit 1
fi

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" run.py \
  --gpu "${GPU}" \
  --data_path "${DATA_PATH}" \
  --loader DrivAerML \
  --task GeoPT_finetune \
  --dynamics drivAerml \
  --seed 42 \
  --prompt_mode manual \
  --drivaer_prompt_mode legacy \
  --use_condition_adapter 0 \
  --use_patch_spectral_adapter 0 \
  --use_drivaer_pressure_adapter 1 \
  --drivaer_pressure_adapter_hidden "${ADAPTER_HIDDEN}" \
  --drivaer_pressure_adapter_case_dim "${CASE_DIM}" \
  --drivaer_pressure_adapter_use_case_token "${USE_CASE_TOKEN}" \
  --drivaer_pressure_adapter_use_residual "${USE_RESIDUAL}" \
  --drivaer_pressure_adapter_use_velocity "${USE_VELOCITY}" \
  --drivaer_pressure_adapter_head_mode "${HEAD_MODE}" \
  --drivaer_pressure_adapter_detach_baseline "${DETACH_BASELINE}" \
  --drivaer_pressure_adapter_scale_max "${SCALE_MAX}" \
  --drivaer_pressure_adapter_bias_scale "${BIAS_SCALE}" \
  --drivaer_pressure_adapter_surface_gamma_max "${SURFACE_GAMMA}" \
  --drivaer_pressure_adapter_volume_gamma_max "${VOLUME_GAMMA}" \
  --drivaer_pressure_adapter_velocity_gamma_max "${VELOCITY_GAMMA}" \
  --drivaer_pressure_adapter_pressure_scale "${PRESSURE_SCALE}" \
  --drivaer_pressure_adapter_residual_scale "${RESIDUAL_SCALE}" \
  --drivaer_pressure_adapter_velocity_scale "${VELOCITY_SCALE}" \
  --drivaer_pressure_adapter_near_sdf_threshold "${NEAR_SDF_THRESHOLD}" \
  --drivaer_pressure_adapter_sdf_scale "${SDF_SCALE}" \
  --drivaer_pressure_adapter_sdf95 "${SDF95}" \
  --drivaer_pressure_adapter_local_stat_mode "${LOCAL_STAT_MODE}" \
  --drivaer_pressure_adapter_local_stat_k "${LOCAL_STAT_K}" \
  --drivaer_pressure_adapter_local_stat_candidate_size "${LOCAL_STAT_CANDIDATE_SIZE}" \
  --drivaer_pressure_adapter_local_stat_chunk "${LOCAL_STAT_CHUNK}" \
  --lambda_drivaer_pressure_adapter "${LAMBDA_ADAPTER}" \
  --use_drivaer_split_loss "${USE_DRIVAER_SPLIT_LOSS}" \
  --use_drivaer_mixed_loss "${USE_DRIVAER_MIXED_LOSS}" \
  --drivaer_full_loss_weight "${DRIVAER_FULL_LOSS_WEIGHT}" \
  --drivaer_pressure_loss_weight "${DRIVAER_PRESSURE_LOSS_WEIGHT}" \
  --drivaer_surface_pressure_loss_weight "${DRIVAER_SURFACE_PRESSURE_LOSS_WEIGHT}" \
  --drivaer_volume_pressure_loss_weight "${DRIVAER_VOLUME_PRESSURE_LOSS_WEIGHT}" \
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
  --finetune_name "${FINETUNE_NAME}" \
  --init_checkpoint_name "${INIT_CHECKPOINT_NAME}"
