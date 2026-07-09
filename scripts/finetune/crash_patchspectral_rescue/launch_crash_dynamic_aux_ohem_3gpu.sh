#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
OUT_DIR="${REPO_ROOT}/analysis/crash_dynamic_aux_ohem"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

# gpu|suffix|use_base|base_weight|extra_layers|extra_weight|ohem
JOBS=(
  "0|e0_dynamic8_no_aux|0|0.0||0.0|0"
  "6|e1_dynamic8_single_aux|1|0.2||0.0|0"
  "7|e2_dynamic8_m3_ohem|1|0.15|2|0.05|1"
)

for job in "${JOBS[@]}"; do
  IFS='|' read -r gpu suffix use_base base_weight extra_layers extra_weight ohem <<< "${job}"
  log_path="${LOG_DIR}/${suffix}.log"
  echo "Launching ${suffix} on GPU ${gpu}"
  (
    export GPU="${gpu}"
    export SAVE_SUFFIX="${suffix}"
    export SEED="42"
    export NORMALIZE="1"
    export NORM_TYPE="UnitTransformer"
    export CRASH_TARGET_TRANSFORM="none"
    export CRASH_PROMPT_MODE="impact_hybrid"
    export CRASH_SAMPLING_MODE="random"
    export CRASH_SAMPLING_SIZE="100000"
    export CRASH_DYNAMIC_SAMPLING="1"
    export CRASH_DYNAMIC_VIEWS="8"
    export USE_CRASH_RESIDUAL_OHEM="${ohem}"
    export CRASH_RESIDUAL_OHEM_RATIO="0.2"
    export CRASH_RESIDUAL_OHEM_WEIGHT="0.1"
    export CRASH_RESIDUAL_OHEM_START_EPOCH="50"
    export CRASH_RESIDUAL_OHEM_RAMP_EPOCHS="20"
    export USE_CONDITION_ADAPTER="0"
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
    export LR="1e-3"
    export USE_INTERMEDIATE_BASE_HEAD="${use_base}"
    export INTERMEDIATE_BASE_LAYER="4"
    export INTERMEDIATE_BASE_HIDDEN="128"
    export INTERMEDIATE_BASE_DETACH="0"
    export INTERMEDIATE_BASE_MODE="auxiliary"
    export INTERMEDIATE_BASE_TARGET="label"
    export INTERMEDIATE_BASE_ZERO_INIT="0"
    export INTERMEDIATE_BASE_EXTRA_LAYERS="${extra_layers}"
    export INTERMEDIATE_BASE_EXTRA_TARGET="knn_smooth"
    export INTERMEDIATE_BASE_EXTRA_WEIGHT="${extra_weight}"
    export USE_INTERMEDIATE_HOTSPOT_AUX="0"
    export LAMBDA_INTERMEDIATE_HOTSPOT="0.0"
    export INTERMEDIATE_BASE_SCHEDULE="cosine_decay"
    export INTERMEDIATE_BASE_DECAY_START="150"
    export LAMBDA_INTERMEDIATE_BASE="${base_weight}"
    export LAMBDA_INTERMEDIATE_RESIDUAL="0.0"
    export USE_EMA="0"
    exec nohup bash "${SCRIPT_DIR}/run_one_crash_patchspectral_rescue.sh"
  ) > "${log_path}" 2>&1 < /dev/null &
  echo "$!" >> "${PID_FILE}"
done

echo "Started PIDs:"
cat "${PID_FILE}"

watcher_log="${LOG_DIR}/auto_collect_after_finish.log"
nohup env PID_FILE="${PID_FILE}" WATCH_REPO_ROOT="${REPO_ROOT}" bash -lc '
set -euo pipefail
while true; do
  alive=0
  while read -r pid; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      alive=$((alive + 1))
    fi
  done < "${PID_FILE}"
  date
  echo "alive=${alive}"
  if [[ "${alive}" -eq 0 ]]; then
    break
  fi
  sleep 300
done
cd "${WATCH_REPO_ROOT}"
source /usr/opt/miniconda3/bin/activate
conda activate geopt
python scripts/finetune/crash_patchspectral_rescue/collect_crash_dynamic_aux_ohem.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Watcher log: ${watcher_log}"
