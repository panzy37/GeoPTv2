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

submit_one "GeoPT_drivAerml_patchspectral_pressure_c1_affine_tiny.sh" "drivAerml_patchspectral_pressure_c1_affine_tiny"
submit_one "GeoPT_drivAerml_patchspectral_pressure_c2_case_affine_tiny.sh" "drivAerml_patchspectral_pressure_c2_case_affine_tiny"
submit_one "GeoPT_drivAerml_patchspectral_pressure_c3_mixed_tiny.sh" "drivAerml_patchspectral_pressure_c3_mixed_tiny"
submit_one "GeoPT_drivAerml_patchspectral_pressure_c4_region_mixed_tiny.sh" "drivAerml_patchspectral_pressure_c4_region_mixed_tiny"
