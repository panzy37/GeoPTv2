#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/panziyu/GeoPTv2/GeoPT}"
cd "${REPO_ROOT}"

OUT_DIR="${REPO_ROOT}/analysis/copartner_replace_refine2/nasa"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

run_one() {
  local gpu="$1"
  local suffix="$2"
  local lr="$3"
  local hidden="$4"
  local weight_decay="$5"
  local pct_start="$6"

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
    --weight_decay "${weight_decay}" \
    --pct_start "${pct_start}" \
    --max_grad_norm 1.0 \
    --eval 0 \
    --save_name "nasa_copartner_replace_refine2_${suffix}" \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

launch() {
  local gpu="$1"
  local suffix="$2"
  local lr="$3"
  local hidden="$4"
  local weight_decay="$5"
  local pct_start="$6"
  local log_path="${LOG_DIR}/${suffix}.log"
  echo "[$(date '+%F %T')] start ${suffix} gpu=${gpu} lr=${lr} hidden=${hidden} wd=${weight_decay} pct_start=${pct_start}" | tee -a "${LOG_DIR}/launch.log"
  (
    set +e
    run_one "${gpu}" "${suffix}" "${lr}" "${hidden}" "${weight_decay}" "${pct_start}"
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

launch "${GPU_T0:-0}" t0_h128_lr52e4 5.2e-4 128 1e-5 0.3
launch "${GPU_T1:-1}" t1_h128_lr58e4 5.8e-4 128 1e-5 0.3
launch "${GPU_T2:-2}" t2_h128_lr60e4 6.0e-4 128 1e-5 0.3
launch "${GPU_T3:-3}" t3_h96_lr55e4 5.5e-4 96 1e-5 0.3
launch "${GPU_T4:-4}" t4_h160_lr55e4 5.5e-4 160 1e-5 0.3
launch "${GPU_T5:-6}" t5_h128_lr55e4_wd5e5 5.5e-4 128 5e-5 0.3
launch "${GPU_T6:-7}" t6_h128_lr55e4_pct02 5.5e-4 128 1e-5 0.2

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
python scripts/finetune/copartner_replace_refine2/collect_nasa_copartner_replace_refine2.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Started PIDs:"
cat "${PID_FILE}"
echo "Logs: ${LOG_DIR}"
echo "Watcher: ${watcher_log}"

