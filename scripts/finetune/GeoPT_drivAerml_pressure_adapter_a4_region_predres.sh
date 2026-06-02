#!/bin/bash
set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
export GPU="${GPU:-0}"
export SAVE_NAME="${SAVE_NAME:-drivAerml_pressure_a4_region_predres}"
export USE_CASE_TOKEN=1
export USE_RESIDUAL=1
export USE_VELOCITY=0
export HEAD_MODE=region
export DETACH_BASELINE=0
export ADAPTER_HIDDEN="${ADAPTER_HIDDEN:-96}"
export SURFACE_GAMMA="${SURFACE_GAMMA:-0.04}"
export VOLUME_GAMMA="${VOLUME_GAMMA:-0.10}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-100.0}"
export LR="${LR:-8e-4}"
export BACKBONE_LR_SCALE="${BACKBONE_LR_SCALE:-1.0}"
export LAMBDA_ADAPTER="${LAMBDA_ADAPTER:-1e-4}"

bash "${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_pressure_adapter_base.sh"
