#!/bin/bash
set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
export GPU="${GPU:-0}"
export SAVE_NAME="${SAVE_NAME:-drivAerml_pressure_a2_case_affine}"
export USE_CASE_TOKEN=1
export USE_RESIDUAL=0
export USE_VELOCITY=0
export HEAD_MODE=shared
export DETACH_BASELINE=0
export LR="${LR:-1e-3}"
export BACKBONE_LR_SCALE="${BACKBONE_LR_SCALE:-1.0}"
export LAMBDA_ADAPTER="${LAMBDA_ADAPTER:-1e-4}"

bash "${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_pressure_adapter_base.sh"
