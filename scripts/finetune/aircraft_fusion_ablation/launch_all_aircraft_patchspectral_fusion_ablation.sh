#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/analysis/aircraft_fusion_position_ablation/logs}"

mkdir -p "${LOG_DIR}"

declare -a NAMES=("l0" "l2" "l4" "l6" "l24" "l46")
declare -a SCRIPTS=(
  "GeoPT_craft_patchspectral_fusion_l0.sh"
  "GeoPT_craft_patchspectral_fusion_l2.sh"
  "GeoPT_craft_patchspectral_fusion_l4.sh"
  "GeoPT_craft_patchspectral_fusion_l6.sh"
  "GeoPT_craft_patchspectral_fusion_l24.sh"
  "GeoPT_craft_patchspectral_fusion_l46.sh"
)
declare -a GPUS=("${GPUS_L0:-0}" "${GPUS_L2:-1}" "${GPUS_L4:-2}" "${GPUS_L6:-3}" "${GPUS_L24:-4}" "${GPUS_L46:-5}")

for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"
  script="${SCRIPTS[$i]}"
  gpu="${GPUS[$i]}"
  log_file="${LOG_DIR}/${name}.log"
  echo "[launch] ${name}: GPU=${gpu} log=${log_file}"
  GPU="${gpu}" nohup bash "${SCRIPT_DIR}/${script}" > "${log_file}" 2>&1 &
done

echo "[launch] all jobs submitted"
echo "[launch] logs: ${LOG_DIR}"
