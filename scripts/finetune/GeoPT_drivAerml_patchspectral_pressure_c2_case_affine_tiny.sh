#!/bin/bash
set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
export GPU="${GPU:-0}"
export SAVE_NAME="${SAVE_NAME:-drivAerml_patchspectral_pressure_c2_case_affine_tiny}"
export USE_CASE_TOKEN=1
export USE_RESIDUAL=0
export USE_VELOCITY=0
export HEAD_MODE=shared
export SCALE_MAX="${SCALE_MAX:-0.0015}"
export BIAS_SCALE="${BIAS_SCALE:-1.0}"
export LAMBDA_ADAPTER="${LAMBDA_ADAPTER:-2e-3}"
export USE_DRIVAER_SPLIT_LOSS=0
export USE_DRIVAER_MIXED_LOSS=0

bash "${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_patchspectral_pressure_base.sh"
