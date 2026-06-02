#!/usr/bin/env bash
set -euo pipefail

# DrivAerML true ConditionAdapter baseline.
# Submit on cluster, for example:
#   yhbatch -p hx -G 1 scripts/finetune/GeoPT_drivAerml_adapter.sh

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
    "/home/panziyu/GeoPTv2/GeoPT"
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
  echo "Cannot find GeoPT repo root. Submit with REPO_ROOT=/absolute/path/to/GeoPT."
  exit 1
fi
cd "${REPO_ROOT}"

DATA_ROOT="${DATA_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data}"
DATA_PATH="${DATA_PATH:-${DATA_ROOT}/drivAerml_npys_official}"
LOG_DIR="${LOG_DIR:-${DATA_ROOT}/logs}"
PYTHON_BIN="${PYTHON_BIN:-python}"

GPU="${GPU:-0}"
NTRAIN="${NTRAIN:-100}"
NTEST="${NTEST:-20}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-1e-3}"
BACKBONE_LR_SCALE="${BACKBONE_LR_SCALE:-1.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
SAVE_NAME="${SAVE_NAME:-drivAerml_geopt_8layers_adapter_basic_l0246}"
FINETUNE_NAME="${FINETUNE_NAME:-GeoPT_8layers}"

DRIVAER_PROMPT_MODE="${DRIVAER_PROMPT_MODE:-legacy}"
DRIVAER_PROMPT_INCIDENCE_SCALE="${DRIVAER_PROMPT_INCIDENCE_SCALE:-0.20}"
DRIVAER_PROMPT_STREAMWISE_SCALE="${DRIVAER_PROMPT_STREAMWISE_SCALE:-0.10}"
DRIVAER_PROMPT_SDF_SCALE="${DRIVAER_PROMPT_SDF_SCALE:-0.05}"
CONDITION_FEATURE_MODE="${CONDITION_FEATURE_MODE:-basic}"
CONDITION_INCLUDE_PROMPT_DELTA="${CONDITION_INCLUDE_PROMPT_DELTA:-0}"
CONDITION_SURFACE_EPS="${CONDITION_SURFACE_EPS:-1e-6}"
ADAPTER_HIDDEN_DIM="${ADAPTER_HIDDEN_DIM:-128}"
ADAPTER_LAYERS="${ADAPTER_LAYERS:-0,2,4,6}"
ADAPTER_MODE="${ADAPTER_MODE:-residual}"
ADAPTER_CONDITIONING="${ADAPTER_CONDITIONING:-flat}"
HIERARCHICAL_ADAPTER_ROLES="${HIERARCHICAL_ADAPTER_ROLES:-}"
FREEZE_BACKBONE_EPOCHS="${FREEZE_BACKBONE_EPOCHS:-20}"
PARTIAL_UNFREEZE_EPOCHS="${PARTIAL_UNFREEZE_EPOCHS:-40}"
PARTIAL_UNFREEZE_LAST_K="${PARTIAL_UNFREEZE_LAST_K:-4}"
LAMBDA_ADAPTER="${LAMBDA_ADAPTER:-0.0}"
DRIVAER_REQUIRE_VOLUME="${DRIVAER_REQUIRE_VOLUME:-1}"

ADAPTER_KAN_GRID_SIZE="${ADAPTER_KAN_GRID_SIZE:-8}"
ADAPTER_KAN_GRID_MIN="${ADAPTER_KAN_GRID_MIN:--2.0}"
ADAPTER_KAN_GRID_MAX="${ADAPTER_KAN_GRID_MAX:-2.0}"
ADAPTER_KAN_USE_BASE="${ADAPTER_KAN_USE_BASE:-1}"
ADAPTER_KAN_SPLINE_ORDER="${ADAPTER_KAN_SPLINE_ORDER:-3}"

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_drivaerml_adapter_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "repo       : $(pwd)"
echo "python     : ${PYTHON_BIN}"
echo "data_path  : ${DATA_PATH}"
echo "gpu        : ${GPU}"
echo "save_name  : ${SAVE_NAME}"
echo "prompt     : mode=${DRIVAER_PROMPT_MODE} incidence=${DRIVAER_PROMPT_INCIDENCE_SCALE} streamwise=${DRIVAER_PROMPT_STREAMWISE_SCALE} sdf=${DRIVAER_PROMPT_SDF_SCALE}"
echo "feat_mode  : ${CONDITION_FEATURE_MODE}"
echo "adapter    : mode=${ADAPTER_MODE} layers=${ADAPTER_LAYERS} hidden=${ADAPTER_HIDDEN_DIM}"
echo "routing    : ${ADAPTER_CONDITIONING}"
echo "schedule   : freeze=${FREEZE_BACKBONE_EPOCHS} partial=${PARTIAL_UNFREEZE_EPOCHS} last_k=${PARTIAL_UNFREEZE_LAST_K}"
echo "log_file   : ${LOG_FILE}"
echo

if ! grep -q '"drivAerml"' exp/GeoPT_finetune.py; then
  echo "This repo may not include DrivAerML ConditionAdapter support."
  echo "Please sync exp/GeoPT_finetune.py and utils/feature_pack.py."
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
  --drivaer_prompt_mode "${DRIVAER_PROMPT_MODE}" \
  --drivaer_prompt_incidence_scale "${DRIVAER_PROMPT_INCIDENCE_SCALE}" \
  --drivaer_prompt_streamwise_scale "${DRIVAER_PROMPT_STREAMWISE_SCALE}" \
  --drivaer_prompt_sdf_scale "${DRIVAER_PROMPT_SDF_SCALE}" \
  --use_condition_adapter 1 \
  --condition_feature_mode "${CONDITION_FEATURE_MODE}" \
  --condition_include_prompt_delta "${CONDITION_INCLUDE_PROMPT_DELTA}" \
  --condition_surface_eps "${CONDITION_SURFACE_EPS}" \
  --adapter_hidden_dim "${ADAPTER_HIDDEN_DIM}" \
  --adapter_layers "${ADAPTER_LAYERS}" \
  --adapter_mode "${ADAPTER_MODE}" \
  --adapter_kan_grid_size "${ADAPTER_KAN_GRID_SIZE}" \
  --adapter_kan_grid_min "${ADAPTER_KAN_GRID_MIN}" \
  --adapter_kan_grid_max "${ADAPTER_KAN_GRID_MAX}" \
  --adapter_kan_use_base "${ADAPTER_KAN_USE_BASE}" \
  --adapter_kan_spline_order "${ADAPTER_KAN_SPLINE_ORDER}" \
  --adapter_conditioning "${ADAPTER_CONDITIONING}" \
  --hierarchical_adapter_roles "${HIERARCHICAL_ADAPTER_ROLES}" \
  --freeze_backbone_epochs "${FREEZE_BACKBONE_EPOCHS}" \
  --partial_unfreeze_epochs "${PARTIAL_UNFREEZE_EPOCHS}" \
  --partial_unfreeze_last_k "${PARTIAL_UNFREEZE_LAST_K}" \
  --lambda_adapter "${LAMBDA_ADAPTER}" \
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
