#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
OUT_DIR="${REPO_ROOT}/analysis/crash_patchspectral_methods_round2"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

JOBS=(
  "0|g0_b4_casescale|1|0"
  "2|g1_b4_hotspotscale|0|1"
  "3|g2_b4_casescale_hotspotscale|1|1"
)

for job in "${JOBS[@]}"; do
  IFS='|' read -r gpu suffix use_case_scale use_hotspot_scale <<< "${job}"
  log_path="${LOG_DIR}/${suffix}.log"
  echo "Launching ${suffix} on GPU ${gpu}"
  (
    export GPU="${gpu}"
    export SAVE_SUFFIX="${suffix}"
    export NORMALIZE="1"
    export NORM_TYPE="UnitTransformer"
    export CRASH_TARGET_TRANSFORM="none"
    export CRASH_PROMPT_MODE="impact_hybrid"
    export USE_CONDITION_ADAPTER="0"
    export CONDITION_FEATURE_MODE="basic"
    export USE_CRASH_ANGLE_HEAD="0"
    export PATCH_OUTPUT_MODE="output_residual"
    export PATCH_LAYERS="4"
    export PATCH_K="32"
    export PATCH_Q_DIM="6"
    export PATCH_FEATURE_MODE="basic"
    export PATCH_CANDIDATE_SIZE="8192"
    export PATCH_TOPK_POOL="8"
    export PATCH_GATE_INIT="0.5"
    export PATCH_LAMBDA="1e-4"
    export PATCH_PERP_WEIGHT="0.3"
    export PATCH_USE_CASE_SCALE="${use_case_scale}"
    export PATCH_USE_HOTSPOT_SCALE="${use_hotspot_scale}"
    export PATCH_CASE_SCALE_HIDDEN="32"
    export PATCH_HOTSPOT_SCALE_HIDDEN="32"
    export LR="1e-3"
    exec bash "${SCRIPT_DIR}/run_one_crash_patchspectral_rescue.sh"
  ) > "${log_path}" 2>&1 < /dev/null &
  echo "$!" >> "${PID_FILE}"
done

echo "Started PIDs:"
cat "${PID_FILE}"

watcher_log="${LOG_DIR}/auto_collect_after_finish.log"
nohup env PID_FILE="${PID_FILE}" WATCH_REPO_ROOT="${REPO_ROOT}" bash -lc '
set -euo pipefail
pid_file="${PID_FILE}"
repo_root="${WATCH_REPO_ROOT}"
while true; do
  alive=0
  while read -r pid; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      alive=$((alive + 1))
    fi
  done < "${pid_file}"
  date
  echo "alive=${alive}"
  if [[ "${alive}" -eq 0 ]]; then
    break
  fi
  sleep 300
done
cd "${repo_root}"
source /usr/opt/miniconda3/bin/activate
conda activate geopt
python scripts/finetune/crash_patchspectral_rescue/collect_crash_patchspectral_methods_round2.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Watcher log: ${watcher_log}"
