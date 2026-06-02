#!/bin/bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
DATA_ROOT="${DATA_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data}"
DATA_PATH="${DATA_PATH:-${DATA_ROOT}/drivAerml_npys_official}"
PYTHON_BIN="${PYTHON_BIN:-/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/env/bin/python}"
GPU="${GPU:-0}"
EPOCHS="${EPOCHS:-200}"
SAVE_NAME="${SAVE_NAME:-drivAerml_psgca_a0_baseline}"

cd "${REPO_ROOT}"

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" run.py \
  --gpu "${GPU}" \
  --data_path "${DATA_PATH}" \
  --loader DrivAerML \
  --task GeoPT_finetune \
  --dynamics drivAerml \
  --seed 42 \
  --prompt_mode manual \
  --use_condition_adapter 0 \
  --use_patch_spectral_adapter 0 \
  --use_drivaer_pressure_adapter 0 \
  --geotype unstructured \
  --space_dim 3 \
  --fun_dim 11 \
  --out_dim 4 \
  --normalize 1 \
  --model Transolver \
  --n_hidden 256 \
  --n_heads 8 \
  --n_layers 8 \
  --mlp_ratio 2 \
  --slice_num 32 \
  --ntrain 100 \
  --ntest 20 \
  --batch-size 1 \
  --epochs "${EPOCHS}" \
  --lr 1e-3 \
  --max_grad_norm 1.0 \
  --eval 0 \
  --save_name "${SAVE_NAME}" \
  --finetune 1 \
  --finetune_name GeoPT_8layers
