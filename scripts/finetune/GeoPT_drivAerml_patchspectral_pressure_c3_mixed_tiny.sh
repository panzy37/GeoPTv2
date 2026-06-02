#!/bin/bash
set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
export GPU="${GPU:-0}"
export SAVE_NAME="${SAVE_NAME:-drivAerml_patchspectral_pressure_c3_mixed_tiny}"
export USE_CASE_TOKEN=1
export USE_RESIDUAL=1
export USE_VELOCITY=0
export HEAD_MODE=surface_volume
export SCALE_MAX="${SCALE_MAX:-0.001}"
export BIAS_SCALE="${BIAS_SCALE:-0.8}"
export SURFACE_GAMMA="${SURFACE_GAMMA:-0.006}"
export VOLUME_GAMMA="${VOLUME_GAMMA:-0.015}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-25.0}"
export LAMBDA_ADAPTER="${LAMBDA_ADAPTER:-2e-3}"
export USE_DRIVAER_SPLIT_LOSS=0
export USE_DRIVAER_MIXED_LOSS=1
export DRIVAER_FULL_LOSS_WEIGHT="${DRIVAER_FULL_LOSS_WEIGHT:-1.0}"
export DRIVAER_PRESSURE_LOSS_WEIGHT="${DRIVAER_PRESSURE_LOSS_WEIGHT:-0.05}"
export DRIVAER_VELOCITY_LOSS_WEIGHT="${DRIVAER_VELOCITY_LOSS_WEIGHT:-0.0}"

bash "${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_patchspectral_pressure_base.sh"
