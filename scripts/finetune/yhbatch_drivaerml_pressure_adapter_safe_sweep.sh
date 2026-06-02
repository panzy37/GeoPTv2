#!/bin/bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
PARTITION="${PARTITION:-hx}"
GPUS="${GPUS:-1}"
GPU="${GPU:-0}"
EPOCHS="${EPOCHS:-200}"
DATA_ROOT="${DATA_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data}"
PYTHON_BIN="${PYTHON_BIN:-/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/env/bin/python}"

submit_one() {
  local script_name="$1"
  local save_name="$2"
  echo "Submitting ${script_name} -> ${save_name}"
  REPO_ROOT="${REPO_ROOT}" \
  DATA_ROOT="${DATA_ROOT}" \
  PYTHON_BIN="${PYTHON_BIN}" \
  GPU="${GPU}" \
  EPOCHS="${EPOCHS}" \
  SAVE_NAME="${save_name}" \
  yhbatch -p "${PARTITION}" -G "${GPUS}" "${REPO_ROOT}/scripts/finetune/${script_name}"
}

submit_one "GeoPT_drivAerml_pressure_adapter_b1_fullrel_affine_safe.sh" "drivAerml_pressure_b1_fullrel_affine_safe"
submit_one "GeoPT_drivAerml_pressure_adapter_b2_fullrel_case_affine_safe.sh" "drivAerml_pressure_b2_fullrel_case_affine_safe"
submit_one "GeoPT_drivAerml_pressure_adapter_b3_mixed_tiny_predres.sh" "drivAerml_pressure_b3_mixed_tiny_predres"
submit_one "GeoPT_drivAerml_pressure_adapter_b4_mixed_region_tiny_predres.sh" "drivAerml_pressure_b4_mixed_region_tiny_predres"
