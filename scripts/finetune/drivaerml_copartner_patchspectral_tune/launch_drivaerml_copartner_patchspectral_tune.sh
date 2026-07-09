#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT}"
PARTITION="${PARTITION:-hx}"
GPUS="${GPUS:-1}"
GPU="${GPU:-0}"
EPOCHS="${EPOCHS:-200}"
DATA_ROOT="${DATA_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data}"
PYTHON_BIN="${PYTHON_BIN:-/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/env/bin/python}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/analysis/drivaerml_copartner_patchspectral_tune}"
LOG_DIR="${OUT_DIR}/submit_logs"
mkdir -p "${LOG_DIR}"

submit_one() {
  local variant="$1"
  local use_pressure="$2"
  local use_direction="$3"
  local direction_weight="$4"
  local learnable_hidden="$5"
  local extra_label="$6"
  local save_name="drivaerml_copartner_patchspectral_tune_${variant}"

  echo "Submitting ${variant}: pressure=${use_pressure} direction=${use_direction} hidden=${learnable_hidden} ${extra_label}"
  REPO_ROOT="${REPO_ROOT}" \
  DATA_ROOT="${DATA_ROOT}" \
  PYTHON_BIN="${PYTHON_BIN}" \
  OUT_DIR="${OUT_DIR}" \
  GPU="${GPU}" \
  EPOCHS="${EPOCHS}" \
  VARIANT="${variant}" \
  SAVE_NAME="${save_name}" \
  USE_PRESSURE_ADAPTER="${use_pressure}" \
  USE_DIRECTION_AUX="${use_direction}" \
  DIRECTION_WEIGHT="${direction_weight}" \
  LEARNABLE_HIDDEN="${learnable_hidden}" \
  yhbatch -p "${PARTITION}" -G "${GPUS}" "${REPO_ROOT}/scripts/finetune/drivaerml_copartner_patchspectral_tune/run_one_drivaerml_copartner_patchspectral.sh" \
    | tee "${LOG_DIR}/${variant}.submit.log"
}

submit_one "p1_patchspectral_fusion_h64_dir0" 0 0 1.0 64 "pure PatchSpectral baseline config"
submit_one "p2_patchspectral_fusion_h64_dir1" 0 1 1.0 64 "pure PatchSpectral + direction aux"
submit_one "c1_pressure_fusion_h64_dir0" 1 0 1.0 64 "pressure-safe PatchSpectral c1 config"
submit_one "c2_pressure_fusion_h64_dir1" 1 1 1.0 64 "pressure-safe PatchSpectral c1 + direction aux"
