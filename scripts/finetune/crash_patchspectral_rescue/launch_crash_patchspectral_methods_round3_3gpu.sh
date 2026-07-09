#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
OUT_DIR="${REPO_ROOT}/analysis/crash_patchspectral_methods_round3"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

JOBS=(
  "0|h0_b4_hotspotmask"
  "2|h1_b4_dualscale_k8k32"
  "3|h2_b4_impactknn_prompt"
)

for job in "${JOBS[@]}"; do
  IFS='|' read -r gpu suffix <<< "${job}"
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
    export PATCH_USE_GATE="1"
    export PATCH_GATE_HIDDEN="64"
    export PATCH_GATE_INIT="0.5"
    export PATCH_LAYERS="4"
    export PATCH_K="32"
    export PATCH_Q_DIM="6"
    export PATCH_FEATURE_MODE="basic"
    export PATCH_CANDIDATE_SIZE="8192"
    export PATCH_TOPK_POOL="8"
    export PATCH_LAMBDA="1e-4"
    export PATCH_STREAM_WEIGHT="1.0"
    export PATCH_PERP_WEIGHT="0.3"
    export PATCH_USE_CASE_SCALE="0"
    export PATCH_USE_HOTSPOT_SCALE="0"
    export PATCH_USE_HOTSPOT_MASK="0"
    export PATCH_HOTSPOT_MASK_HIDDEN="32"
    export PATCH_HOTSPOT_MASK_INIT="0.9"
    export PATCH_SECONDARY_K="0"
    export PATCH_CRASH_KNN_NORMAL_WEIGHT="0.0"
    export LR="1e-3"

    case "${suffix}" in
      h0_b4_hotspotmask)
        export PATCH_USE_HOTSPOT_MASK="1"
        ;;
      h1_b4_dualscale_k8k32)
        export PATCH_SECONDARY_K="8"
        ;;
      h2_b4_impactknn_prompt)
        export PATCH_FEATURE_MODE="crash_impact_prompt_streamknn"
        export PATCH_Q_DIM="10"
        export PATCH_CRASH_KNN_NORMAL_WEIGHT="0.25"
        ;;
    esac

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
python scripts/finetune/crash_patchspectral_rescue/collect_crash_patchspectral_methods_round3.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Watcher log: ${watcher_log}"
