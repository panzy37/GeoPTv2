#!/usr/bin/env bash
set -euo pipefail

export SAVE_NAME="${SAVE_NAME:-drivAerml_patchspectral_input_surface_absxyz_l6_k16_lf8_gate05_lr1e3}"
export PATCH_OUTPUT_MODE="${PATCH_OUTPUT_MODE:-hidden}"
export PATCH_FEATURE_MODE="${PATCH_FEATURE_MODE:-drivaer_surface_absxyz}"
export PATCH_USE_GATE="${PATCH_USE_GATE:-1}"
export PATCH_GATE_INIT="${PATCH_GATE_INIT:-0.5}"
export PATCH_LAYERS="${PATCH_LAYERS:-6}"
export PATCH_K="${PATCH_K:-16}"
export PATCH_Q_DIM="${PATCH_Q_DIM:-9}"
export PATCH_LOW_FREQ_MODES="${PATCH_LOW_FREQ_MODES:-8}"
export PATCH_CANDIDATE_SIZE="${PATCH_CANDIDATE_SIZE:-4096}"
export LR="${LR:-1e-3}"
export LAMBDA_PATCH_SPECTRAL="${LAMBDA_PATCH_SPECTRAL:-1e-4}"
export USE_DRIVAER_SPLIT_LOSS="${USE_DRIVAER_SPLIT_LOSS:-0}"

REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
bash "${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_patchspectral.sh"
