#!/bin/bash
set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
export GPU="${GPU:-0}"
export SAVE_NAME="${SAVE_NAME:-drivAerml_pressure_b4_mixed_region_tiny_predres}"
export USE_CASE_TOKEN=1
export USE_RESIDUAL=1
export USE_VELOCITY=0
export HEAD_MODE=region
export DETACH_BASELINE=0
export USE_DRIVAER_SPLIT_LOSS=0
export USE_DRIVAER_MIXED_LOSS=1
export DRIVAER_FULL_LOSS_WEIGHT="${DRIVAER_FULL_LOSS_WEIGHT:-1.0}"
export DRIVAER_PRESSURE_LOSS_WEIGHT="${DRIVAER_PRESSURE_LOSS_WEIGHT:-0.10}"
export DRIVAER_VELOCITY_LOSS_WEIGHT="${DRIVAER_VELOCITY_LOSS_WEIGHT:-0.02}"
export SCALE_MAX="${SCALE_MAX:-0.002}"
export BIAS_SCALE="${BIAS_SCALE:-1.5}"
export SURFACE_GAMMA="${SURFACE_GAMMA:-0.010}"
export VOLUME_GAMMA="${VOLUME_GAMMA:-0.025}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-35.0}"
export ADAPTER_HIDDEN="${ADAPTER_HIDDEN:-64}"
export LR="${LR:-7e-4}"
export BACKBONE_LR_SCALE="${BACKBONE_LR_SCALE:-1.0}"
export LAMBDA_ADAPTER="${LAMBDA_ADAPTER:-1e-3}"

bash "${REPO_ROOT}/scripts/finetune/GeoPT_drivAerml_pressure_adapter_base.sh"
