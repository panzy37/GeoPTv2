#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
OUT_DIR="${REPO_ROOT}/analysis/dtchull_fusion_position_ablation"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

# Eight jobs: all valid single hidden-fusion positions plus the AirCraft-best late pair.
JOBS=(
  "0 l0 0"
  "1 l1 1"
  "2 l2 2"
  "3 l3 3"
  "4 l4 4"
  "5 l5 5"
  "6 l6 6"
  "5,6 l56 7"
)

for job in "${JOBS[@]}"; do
  read -r layers suffix gpu <<< "${job}"
  log_path="${LOG_DIR}/${suffix}.log"
  echo "Launching ${suffix}: layers=${layers}, gpu=${gpu}, log=${log_path}"
  (
    export FUSION_LAYERS="${layers}"
    export SAVE_SUFFIX="${suffix}"
    export GPU="${gpu}"
    export EPOCHS="${EPOCHS:-200}"
    export LR="${LR:-5e-4}"
    exec bash "${SCRIPT_DIR}/run_one_dtchull_patchspectral_hidden_fusion.sh"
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
python scripts/finetune/dtchull_fusion_ablation/collect_dtchull_fusion_ablation.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Watcher log: ${watcher_log}"
