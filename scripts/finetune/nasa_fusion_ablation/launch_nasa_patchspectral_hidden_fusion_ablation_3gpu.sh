#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/analysis/nasa_fusion_position_ablation/logs}"

mkdir -p "${LOG_DIR}"

run_slot() {
  local gpu="$1"
  shift
  local slot_log="${LOG_DIR}/slot_gpu${gpu}.log"
  (
    set -euo pipefail
    for spec in "$@"; do
      local name="${spec%%:*}"
      local layers="${spec#*:}"
      local log_file="${LOG_DIR}/${name}.log"
      echo "[slot GPU=${gpu}] start ${name}: layers=${layers} log=${log_file}"
      FUSION_LAYERS="${layers}" SAVE_SUFFIX="${name}" GPU="${gpu}" bash "${SCRIPT_DIR}/run_one_nasa_patchspectral_hidden_fusion.sh" > "${log_file}" 2>&1
      echo "[slot GPU=${gpu}] done ${name}"
    done
  ) > "${slot_log}" 2>&1 &
  echo "[launch] slot GPU=${gpu}: $* slot_log=${slot_log}"
}

run_slot "${GPU_SLOT_A:-0}" "l1:1" "l13:1,3" "l56:5,6"
run_slot "${GPU_SLOT_B:-2}" "l3:3" "l35:3,5"
run_slot "${GPU_SLOT_C:-3}" "l5:5" "l46:4,6"

echo "[launch] NASA hidden-fusion ablation queued on 3 GPUs"
echo "[launch] logs: ${LOG_DIR}"
