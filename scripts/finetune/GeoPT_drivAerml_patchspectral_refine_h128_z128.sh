#!/usr/bin/env bash
set -euo pipefail

export SAVE_NAME="${SAVE_NAME:-drivAerml_patchspectral_refine_gate05_k16_lf8_h128_z128_lr8e4}"
export PATCH_OUTPUT_MODE="${PATCH_OUTPUT_MODE:-hidden}"
export PATCH_USE_GATE="${PATCH_USE_GATE:-1}"
export PATCH_GATE_INIT="${PATCH_GATE_INIT:-0.5}"
export PATCH_GATE_HIDDEN="${PATCH_GATE_HIDDEN:-128}"
export PATCH_K="${PATCH_K:-16}"
export PATCH_LOW_FREQ_MODES="${PATCH_LOW_FREQ_MODES:-8}"
export PATCH_HIDDEN="${PATCH_HIDDEN:-128}"
export PATCH_Z_DIM="${PATCH_Z_DIM:-128}"
export PATCH_CANDIDATE_SIZE="${PATCH_CANDIDATE_SIZE:-4096}"
export LR="${LR:-8e-4}"
export LAMBDA_PATCH_SPECTRAL="${LAMBDA_PATCH_SPECTRAL:-1e-4}"
export USE_DRIVAER_SPLIT_LOSS="${USE_DRIVAER_SPLIT_LOSS:-0}"

REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
bash "${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_patchspectral.sh"
