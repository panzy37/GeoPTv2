#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/analysis/aircraft_fusion_position_ablation_odd/logs}"

mkdir -p "${LOG_DIR}"

declare -a NAMES=("l1" "l3" "l5" "l13" "l35" "l135")
declare -a LAYERS=("1" "3" "5" "1,3" "3,5" "1,3,5")
declare -a GPUS=("${GPUS_L1:-0}" "${GPUS_L3:-1}" "${GPUS_L5:-2}" "${GPUS_L13:-3}" "${GPUS_L35:-4}" "${GPUS_L135:-5}")

for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"
  layers="${LAYERS[$i]}"
  gpu="${GPUS[$i]}"
  log_file="${LOG_DIR}/${name}.log"
  echo "[launch] ${name}: layers=${layers} GPU=${gpu} log=${log_file}"
  FUSION_LAYERS="${layers}" SAVE_SUFFIX="${name}" GPU="${gpu}" nohup bash "${SCRIPT_DIR}/run_one_aircraft_patchspectral_fusion.sh" > "${log_file}" 2>&1 &
done

echo "[launch] odd-index jobs submitted"
echo "[launch] logs: ${LOG_DIR}"
