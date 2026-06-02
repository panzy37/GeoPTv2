#!/usr/bin/env bash
set -euo pipefail

# A3 mild: weaker volume/wake weights in case split supervision over-dominates.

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
export SAVE_NAME="${SAVE_NAME:-drivAerml_patchspectral_a3_freqconv_coeffstats_wake_vel05}"
export PATCH_OUTPUT_MODE="${PATCH_OUTPUT_MODE:-hidden}"
export PATCH_USE_GATE="${PATCH_USE_GATE:-1}"
export PATCH_GATE_INIT="${PATCH_GATE_INIT:-0.5}"
export PATCH_GATE_HIDDEN="${PATCH_GATE_HIDDEN:-64}"
export PATCH_FREQ_MIXER="${PATCH_FREQ_MIXER:-conv}"
export PATCH_FREQ_MIXER_KERNEL="${PATCH_FREQ_MIXER_KERNEL:-3}"
export PATCH_USE_COEFF_STATS="${PATCH_USE_COEFF_STATS:-1}"
export PATCH_K="${PATCH_K:-16}"
export PATCH_Q_DIM="${PATCH_Q_DIM:-9}"
export PATCH_LOW_FREQ_MODES="${PATCH_LOW_FREQ_MODES:-8}"
export PATCH_CANDIDATE_SIZE="${PATCH_CANDIDATE_SIZE:-4096}"
export LR="${LR:-8e-4}"
export LAMBDA_PATCH_SPECTRAL="${LAMBDA_PATCH_SPECTRAL:-1e-4}"
export USE_DRIVAER_SPLIT_LOSS="${USE_DRIVAER_SPLIT_LOSS:-1}"
export DRIVAER_PRESSURE_LOSS_WEIGHT="${DRIVAER_PRESSURE_LOSS_WEIGHT:-1.0}"
export DRIVAER_VELOCITY_LOSS_WEIGHT="${DRIVAER_VELOCITY_LOSS_WEIGHT:-0.5}"
export DRIVAER_WAKE_LOSS_WEIGHT="${DRIVAER_WAKE_LOSS_WEIGHT:-0.2}"
export DRIVAER_WAKE_X_NORM_THRESHOLD="${DRIVAER_WAKE_X_NORM_THRESHOLD:-0.6}"

bash "${BASE_SCRIPT}"
