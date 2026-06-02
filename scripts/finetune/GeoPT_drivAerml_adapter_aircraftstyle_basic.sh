#!/usr/bin/env bash
set -euo pipefail

# AirCraft-style DrivAerML adapter: keep ConditionAdapter input as basic,
# but make the GeoPT prompt point-wise/surface-aware.

find_repo_root() {
  local candidates=("${REPO_ROOT:-}" "${SLURM_SUBMIT_DIR:-}" "${YH_SUBMIT_DIR:-}" "${PWD:-}" "/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT" "/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/GeoPT" "/home/panziyu/GeoPTv2/GeoPT")
  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -n "${candidate}" && -f "${candidate}/scripts/finetune/GeoPT_drivAerml_adapter.sh" ]]; then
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

export GPU="${GPU:-0}"
export SAVE_NAME="${SAVE_NAME:-drivAerml_geopt_8layers_adapter_aircraftstyle_basic_l0246}"
export DRIVAER_PROMPT_MODE="${DRIVAER_PROMPT_MODE:-surface_aware}"
export DRIVAER_PROMPT_INCIDENCE_SCALE="${DRIVAER_PROMPT_INCIDENCE_SCALE:-0.20}"
export DRIVAER_PROMPT_STREAMWISE_SCALE="${DRIVAER_PROMPT_STREAMWISE_SCALE:-0.10}"
export CONDITION_FEATURE_MODE="${CONDITION_FEATURE_MODE:-basic}"
export ADAPTER_MODE="${ADAPTER_MODE:-residual}"
export ADAPTER_HIDDEN_DIM="${ADAPTER_HIDDEN_DIM:-128}"
export ADAPTER_LAYERS="${ADAPTER_LAYERS:-0,2,4,6}"
export FREEZE_BACKBONE_EPOCHS="${FREEZE_BACKBONE_EPOCHS:-20}"
export PARTIAL_UNFREEZE_EPOCHS="${PARTIAL_UNFREEZE_EPOCHS:-40}"
export PARTIAL_UNFREEZE_LAST_K="${PARTIAL_UNFREEZE_LAST_K:-4}"
export LR="${LR:-1e-3}"
export MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"

bash "${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_adapter.sh"
