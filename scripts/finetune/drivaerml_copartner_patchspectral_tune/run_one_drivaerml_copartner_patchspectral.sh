#!/usr/bin/env bash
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
PYTHON_BIN="${PYTHON_BIN:-/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/env/bin/python}"

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/analysis/drivaerml_copartner_patchspectral_tune}"
LOG_DIR="${LOG_DIR:-${OUT_DIR}/logs}"
mkdir -p "${LOG_DIR}"

VARIANT="${VARIANT:?VARIANT is required}"
SAVE_NAME="${SAVE_NAME:-drivaerml_copartner_patchspectral_tune_${VARIANT}}"
LOG_FILE="${LOG_DIR}/${VARIANT}.log"

GPU="${GPU:-0}"
NTRAIN="${NTRAIN:-100}"
NTEST="${NTEST:-20}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-1e-3}"
BACKBONE_LR_SCALE="${BACKBONE_LR_SCALE:-1.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
FINETUNE_NAME="${FINETUNE_NAME:-GeoPT_8layers}"

LEARNABLE_HIDDEN="${LEARNABLE_HIDDEN:-64}"
USE_DIRECTION_AUX="${USE_DIRECTION_AUX:-0}"
DIRECTION_WEIGHT="${DIRECTION_WEIGHT:-1.0}"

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
PATCH_GATE_INIT="${PATCH_GATE_INIT:-0.5}"
PATCH_FREQ_MIXER="${PATCH_FREQ_MIXER:-mlp}"
PATCH_FREQ_MIXER_KERNEL="${PATCH_FREQ_MIXER_KERNEL:-3}"
PATCH_USE_COEFF_STATS="${PATCH_USE_COEFF_STATS:-0}"
LAMBDA_PATCH_SPECTRAL="${LAMBDA_PATCH_SPECTRAL:-1e-4}"

USE_PRESSURE_ADAPTER="${USE_PRESSURE_ADAPTER:-0}"
USE_CASE_TOKEN="${USE_CASE_TOKEN:-0}"
USE_RESIDUAL="${USE_RESIDUAL:-0}"
USE_VELOCITY="${USE_VELOCITY:-0}"
HEAD_MODE="${HEAD_MODE:-shared}"
DETACH_BASELINE="${DETACH_BASELINE:-0}"
ADAPTER_HIDDEN="${ADAPTER_HIDDEN:-64}"
CASE_DIM="${CASE_DIM:-64}"
SCALE_MAX="${SCALE_MAX:-0.0015}"
BIAS_SCALE="${BIAS_SCALE:-1.0}"
SURFACE_GAMMA="${SURFACE_GAMMA:-0.010}"
VOLUME_GAMMA="${VOLUME_GAMMA:-0.025}"
VELOCITY_GAMMA="${VELOCITY_GAMMA:-0.03}"
PRESSURE_SCALE="${PRESSURE_SCALE:-500.0}"
RESIDUAL_SCALE="${RESIDUAL_SCALE:-35.0}"
VELOCITY_SCALE="${VELOCITY_SCALE:-20.0}"
NEAR_SDF_THRESHOLD="${NEAR_SDF_THRESHOLD:-0.35}"
SDF_SCALE="${SDF_SCALE:-0.006}"
SDF95="${SDF95:-0.429}"
LOCAL_STAT_MODE="${LOCAL_STAT_MODE:-region}"
LOCAL_STAT_K="${LOCAL_STAT_K:-16}"
LOCAL_STAT_CANDIDATE_SIZE="${LOCAL_STAT_CANDIDATE_SIZE:-4096}"
LOCAL_STAT_CHUNK="${LOCAL_STAT_CHUNK:-512}"
LAMBDA_ADAPTER="${LAMBDA_ADAPTER:-2e-3}"

USE_DRIVAER_SPLIT_LOSS="${USE_DRIVAER_SPLIT_LOSS:-0}"
USE_DRIVAER_MIXED_LOSS="${USE_DRIVAER_MIXED_LOSS:-0}"
DRIVAER_FULL_LOSS_WEIGHT="${DRIVAER_FULL_LOSS_WEIGHT:-1.0}"
DRIVAER_PRESSURE_LOSS_WEIGHT="${DRIVAER_PRESSURE_LOSS_WEIGHT:-0.0}"
DRIVAER_SURFACE_PRESSURE_LOSS_WEIGHT="${DRIVAER_SURFACE_PRESSURE_LOSS_WEIGHT:-0.0}"
DRIVAER_VOLUME_PRESSURE_LOSS_WEIGHT="${DRIVAER_VOLUME_PRESSURE_LOSS_WEIGHT:-0.0}"
DRIVAER_VELOCITY_LOSS_WEIGHT="${DRIVAER_VELOCITY_LOSS_WEIGHT:-0.0}"
DRIVAER_WAKE_LOSS_WEIGHT="${DRIVAER_WAKE_LOSS_WEIGHT:-0.0}"
DRIVAER_WAKE_X_NORM_THRESHOLD="${DRIVAER_WAKE_X_NORM_THRESHOLD:-0.62}"
DRIVAER_SPLIT_SURFACE_EPS="${DRIVAER_SPLIT_SURFACE_EPS:-1e-6}"
DRIVAER_REQUIRE_VOLUME="${DRIVAER_REQUIRE_VOLUME:-1}"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "repo        : $(pwd)"
echo "python      : ${PYTHON_BIN}"
echo "data_path   : ${DATA_PATH}"
echo "variant     : ${VARIANT}"
echo "save_name   : ${SAVE_NAME}"
echo "epochs/lr   : ${EPOCHS} / ${LR}"
echo "coauthor    : fusion=1 hidden=${LEARNABLE_HIDDEN} direction=${USE_DIRECTION_AUX} weight=${DIRECTION_WEIGHT}"
echo "patch       : ${PATCH_OUTPUT_MODE} gate=${PATCH_USE_GATE} k=${PATCH_K} lf=${PATCH_LOW_FREQ_MODES} layers=${PATCH_LAYERS}"
echo "pressure    : enabled=${USE_PRESSURE_ADAPTER} case=${USE_CASE_TOKEN} residual=${USE_RESIDUAL} head=${HEAD_MODE}"
echo "log_file    : ${LOG_FILE}"
echo

if ! grep -q "use_learnable_prompt_fusion" run.py; then
  echo "Missing coauthor learnable prompt fusion CLI."
  exit 1
fi
if ! grep -q "use_patch_spectral_adapter" run.py; then
  echo "Missing PatchSpectral CLI."
  exit 1
fi
if [[ "${USE_PRESSURE_ADAPTER}" == "1" ]] && ! grep -q "use_drivaer_pressure_adapter" run.py; then
  echo "Missing DrivAer pressure adapter CLI."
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
  --use_learnable_dynamics_prompt 1 \
  --learnable_dynamics_hidden "${LEARNABLE_HIDDEN}" \
  --use_learnable_prompt_fusion 1 \
  --learnable_prompt_fusion_hidden 32 \
  --use_direction_aux_loss "${USE_DIRECTION_AUX}" \
  --direction_aux_weight "${DIRECTION_WEIGHT}" \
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
  --use_drivaer_pressure_adapter "${USE_PRESSURE_ADAPTER}" \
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
  --finetune_name "${FINETUNE_NAME}"
