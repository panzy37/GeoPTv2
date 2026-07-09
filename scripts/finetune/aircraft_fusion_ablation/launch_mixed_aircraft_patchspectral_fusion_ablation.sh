#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/analysis/aircraft_fusion_position_ablation_mixed/logs}"

mkdir -p "${LOG_DIR}"

declare -a NAMES=("l12" "l23" "l34" "l45" "l56")
declare -a LAYERS=("1,2" "2,3" "3,4" "4,5" "5,6")
declare -a GPUS=("${GPUS_L12:-0}" "${GPUS_L23:-1}" "${GPUS_L34:-2}" "${GPUS_L45:-3}" "${GPUS_L56:-4}")

for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"
  layers="${LAYERS[$i]}"
  gpu="${GPUS[$i]}"
  log_file="${LOG_DIR}/${name}.log"
  echo "[launch] ${name}: layers=${layers} GPU=${gpu} log=${log_file}"
  FUSION_LAYERS="${layers}" SAVE_SUFFIX="${name}" GPU="${gpu}" nohup bash "${SCRIPT_DIR}/run_one_aircraft_patchspectral_fusion.sh" > "${log_file}" 2>&1 &
done

echo "[launch] mixed-parity jobs submitted"
echo "[launch] logs: ${LOG_DIR}"
