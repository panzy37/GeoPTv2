#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
OUT_DIR="${REPO_ROOT}/analysis/crash_patchspectral_rescue_round2"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

JOBS=(
  "0|b0_a1_l3|3|16|4096|4|0.5|1e-4|0.3"
  "1|b1_a1_l5|5|16|4096|4|0.5|1e-4|0.3"
  "2|b2_a1_l34|3,4|16|4096|4|0.5|1e-4|0.3"
  "3|b3_a1_k8_topk2|4|8|4096|2|0.5|1e-4|0.3"
  "4|b4_a1_k32_c8192_topk8|4|32|8192|8|0.5|1e-4|0.3"
  "5|b5_a1_gate09|4|16|4096|4|0.9|1e-4|0.3"
  "6|b6_a1_lambda0|4|16|4096|4|0.5|0.0|0.3"
  "7|b7_a1_perp01|4|16|4096|4|0.5|1e-4|0.1"
)

for job in "${JOBS[@]}"; do
  IFS='|' read -r gpu suffix patch_layers patch_k candidate_size topk_pool gate_init patch_lambda perp_weight <<< "${job}"
  log_path="${LOG_DIR}/${suffix}.log"
  echo "Launching ${suffix} on GPU ${gpu}"
  (
    export GPU="${gpu}"
    export SAVE_SUFFIX="${suffix}"
    export CRASH_PROMPT_MODE="impact_hybrid"
    export USE_CONDITION_ADAPTER="0"
    export CONDITION_FEATURE_MODE="basic"
    export USE_CRASH_ANGLE_HEAD="0"
    export PATCH_OUTPUT_MODE="output_residual"
    export PATCH_LAYERS="${patch_layers}"
    export PATCH_K="${patch_k}"
    export PATCH_CANDIDATE_SIZE="${candidate_size}"
    export PATCH_TOPK_POOL="${topk_pool}"
    export PATCH_GATE_INIT="${gate_init}"
    export PATCH_LAMBDA="${patch_lambda}"
    export PATCH_PERP_WEIGHT="${perp_weight}"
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
python scripts/finetune/crash_patchspectral_rescue/collect_crash_patchspectral_rescue_round2.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Watcher log: ${watcher_log}"
