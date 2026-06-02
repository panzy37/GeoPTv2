#!/bin/bash
set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
export GPU="${GPU:-0}"
export SAVE_NAME="${SAVE_NAME:-drivAerml_pressure_b2_fullrel_case_affine_safe}"
export USE_CASE_TOKEN=1
export USE_RESIDUAL=0
export USE_VELOCITY=0
export HEAD_MODE=shared
export DETACH_BASELINE=0
export USE_DRIVAER_SPLIT_LOSS=0
export USE_DRIVAER_MIXED_LOSS=0
export SCALE_MAX="${SCALE_MAX:-0.003}"
export BIAS_SCALE="${BIAS_SCALE:-2.0}"
export LR="${LR:-8e-4}"
export BACKBONE_LR_SCALE="${BACKBONE_LR_SCALE:-1.0}"
export LAMBDA_ADAPTER="${LAMBDA_ADAPTER:-5e-4}"

bash "${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_pressure_adapter_base.sh"
