#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
OUT_DIR="${REPO_ROOT}/analysis/crash_patchspectral_rescue"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

JOBS=(
  "0|a0_plain_outres_l4_lr1e3|legacy|0|basic|0|output_residual|4|1e-3"
  "1|a1_plain_outres_l4_impact_lr1e3|impact_hybrid|0|basic|0|output_residual|4|1e-3"
  "2|a2_adapter_outres_l4_impact_lr1e3|impact_hybrid|1|compact_enhanced|0|output_residual|4|1e-3"
  "3|a3_adapter_outres_l4_impact_angle_lr1e3|impact_hybrid|1|compact_enhanced|1|output_residual|4|1e-3"
)

for job in "${JOBS[@]}"; do
  IFS='|' read -r gpu suffix prompt_mode use_adapter cond_mode use_angle patch_mode patch_layers lr <<< "${job}"
  log_path="${LOG_DIR}/${suffix}.log"
  echo "Launching ${suffix} on GPU ${gpu}"
  (
    export GPU="${gpu}"
    export SAVE_SUFFIX="${suffix}"
    export CRASH_PROMPT_MODE="${prompt_mode}"
    export USE_CONDITION_ADAPTER="${use_adapter}"
    export CONDITION_FEATURE_MODE="${cond_mode}"
    export USE_CRASH_ANGLE_HEAD="${use_angle}"
    export PATCH_OUTPUT_MODE="${patch_mode}"
    export PATCH_LAYERS="${patch_layers}"
    export LR="${lr}"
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
set --
source /usr/opt/miniconda3/bin/activate
conda activate geopt
python scripts/finetune/crash_patchspectral_rescue/collect_crash_patchspectral_rescue.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Watcher log: ${watcher_log}"
