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
    if [[ -n "${candidate}" && -f "${candidate}/run.py" && -f "${candidate}/scripts/finetune/GeoPT_drivAerml_patchspectral.sh" ]]; then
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
BASE_SCRIPT="${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_patchspectral.sh"

export GPU="${GPU:-0}"
export SAVE_NAME="${SAVE_NAME:-drivAerml_patchspectral_sweep_g6_outputres_split_k32_lf8_vel05_lr3e4}"
export PATCH_OUTPUT_MODE="${PATCH_OUTPUT_MODE:-output_residual}"
export PATCH_USE_GATE="${PATCH_USE_GATE:-0}"
export PATCH_K="${PATCH_K:-32}"
export PATCH_LOW_FREQ_MODES="${PATCH_LOW_FREQ_MODES:-8}"
export PATCH_CANDIDATE_SIZE="${PATCH_CANDIDATE_SIZE:-8192}"
export LR="${LR:-3e-4}"
export LAMBDA_PATCH_SPECTRAL="${LAMBDA_PATCH_SPECTRAL:-1e-4}"
export USE_DRIVAER_SPLIT_LOSS="${USE_DRIVAER_SPLIT_LOSS:-1}"
export DRIVAER_PRESSURE_LOSS_WEIGHT="${DRIVAER_PRESSURE_LOSS_WEIGHT:-1.0}"
export DRIVAER_VELOCITY_LOSS_WEIGHT="${DRIVAER_VELOCITY_LOSS_WEIGHT:-0.5}"

bash "${BASE_SCRIPT}"
