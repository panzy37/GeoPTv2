#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/panziyu/GeoPTv2/GeoPT}"
cd "${REPO_ROOT}"

OUT_DIR="${REPO_ROOT}/analysis/copartner_replace_sweep/nasa"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

run_one() {
  local gpu="$1"
  local suffix="$2"
  local lr="$3"
  local hidden="$4"
  local backbone_lr_scale="$5"
  local weight_decay="$6"

  source /usr/opt/miniconda3/bin/activate base
  conda activate geopt

  python run.py \
    --gpu "${gpu}" \
    --data_path ./nasa_npys \
    --loader NASA \
    --task GeoPT_finetune \
    --dynamics nasa \
    --seed 42 \
    --prompt_mode manual \
    --use_learnable_dynamics_prompt 1 \
    --learnable_dynamics_hidden "${hidden}" \
    --use_learnable_prompt_fusion 0 \
    --backbone_prompt_source learnable \
    --use_direction_aux_loss 0 \
    --use_condition_adapter 0 \
    --use_patch_spectral_adapter 0 \
    --geotype unstructured \
    --space_dim 3 \
    --fun_dim 11 \
    --out_dim 1 \
    --normalize 0 \
    --model Transolver \
    --n_hidden 256 \
    --n_heads 8 \
    --n_layers 8 \
    --mlp_ratio 2 \
    --slice_num 32 \
    --ntrain 105 \
    --ntest 44 \
    --batch-size 1 \
    --epochs "${EPOCHS:-200}" \
    --lr "${lr}" \
    --backbone_lr_scale "${backbone_lr_scale}" \
    --weight_decay "${weight_decay}" \
    --max_grad_norm 1.0 \
    --eval 0 \
    --save_name "nasa_copartner_replace_sweep_${suffix}" \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

launch() {
  local gpu="$1"
  local suffix="$2"
  local lr="$3"
  local hidden="$4"
  local backbone_lr_scale="$5"
  local weight_decay="$6"
  local log_path="${LOG_DIR}/${suffix}.log"
  echo "[$(date '+%F %T')] start ${suffix} gpu=${gpu} lr=${lr} hidden=${hidden} backbone_lr_scale=${backbone_lr_scale} wd=${weight_decay}" | tee -a "${LOG_DIR}/launch.log"
  (
    set +e
    run_one "${gpu}" "${suffix}" "${lr}" "${hidden}" "${backbone_lr_scale}" "${weight_decay}"
    status=$?
    if [[ "${status}" -eq 0 ]]; then
      echo "[$(date '+%F %T')] done ${suffix}" | tee -a "${LOG_DIR}/launch.log"
    else
      echo "[$(date '+%F %T')] failed ${suffix} status=${status}" | tee -a "${LOG_DIR}/launch.log"
    fi
    exit "${status}"
  ) > "${log_path}" 2>&1 < /dev/null &
  echo "$!" >> "${PID_FILE}"
}

launch "${GPU_R0:-1}" r0_lr3e4 3e-4 64 1.0 1e-5
launch "${GPU_R1:-2}" r1_lr7e4 7e-4 64 1.0 1e-5
launch "${GPU_R2:-3}" r2_hidden32 5e-4 32 1.0 1e-5
launch "${GPU_R3:-4}" r3_hidden128 5e-4 128 1.0 1e-5
launch "${GPU_R4:-6}" r4_backbone_lr05 5e-4 64 0.5 1e-5
launch "${GPU_R5:-7}" r5_wd5e5 5e-4 64 1.0 5e-5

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
python scripts/finetune/copartner_replace_sweep/collect_nasa_copartner_replace_sweep.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Started PIDs:"
cat "${PID_FILE}"
echo "Logs: ${LOG_DIR}"
echo "Watcher: ${watcher_log}"

