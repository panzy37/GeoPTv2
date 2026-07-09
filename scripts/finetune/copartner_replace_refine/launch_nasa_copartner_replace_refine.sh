#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/panziyu/GeoPTv2/GeoPT}"
cd "${REPO_ROOT}"

OUT_DIR="${REPO_ROOT}/analysis/copartner_replace_refine/nasa"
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
  local use_patch="$7"
  local patch_lambda="$8"

  source /usr/opt/miniconda3/bin/activate base
  conda activate geopt

  local patch_args=(
    --use_patch_spectral_adapter "${use_patch}"
    --patch_spectral_train_mode joint_finetune
    --patch_spectral_output_mode hidden
    --patch_spectral_feature_mode adapter_basic
    --patch_spectral_transform dct
    --patch_spectral_low_freq_modes 6
    --patch_spectral_layers 3
    --patch_spectral_k 16
    --patch_spectral_q_dim 14
    --patch_spectral_hidden 64
    --patch_spectral_z_dim 64
    --patch_spectral_knn_chunk 512
    --patch_spectral_candidate_size 8192
    --patch_spectral_nasa_stream_eta 0.5
    --patch_spectral_prompt_source manual
    --lambda_patch_spectral "${patch_lambda}"
  )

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
    "${patch_args[@]}" \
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
    --save_name "nasa_copartner_replace_refine_${suffix}" \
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
  local use_patch="$7"
  local patch_lambda="$8"
  local log_path="${LOG_DIR}/${suffix}.log"
  echo "[$(date '+%F %T')] start ${suffix} gpu=${gpu} lr=${lr} hidden=${hidden} backbone_lr_scale=${backbone_lr_scale} wd=${weight_decay} ps=${use_patch} lambda=${patch_lambda}" | tee -a "${LOG_DIR}/launch.log"
  (
    set +e
    run_one "${gpu}" "${suffix}" "${lr}" "${hidden}" "${backbone_lr_scale}" "${weight_decay}" "${use_patch}" "${patch_lambda}"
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

launch "${GPU_Q0:-0}" q0_h128_lr45e4 4.5e-4 128 1.0 1e-5 0 0.0
launch "${GPU_Q1:-1}" q1_h128_lr55e4 5.5e-4 128 1.0 1e-5 0 0.0
launch "${GPU_Q2:-2}" q2_h128_backbone_lr12 5e-4 128 1.2 1e-5 0 0.0
launch "${GPU_Q3:-3}" q3_h192 5e-4 192 1.0 1e-5 0 0.0
launch "${GPU_Q4:-4}" q4_h128_wd1e4 5e-4 128 1.0 1e-4 0 0.0
launch "${GPU_Q5:-6}" q5_h128_ps_manual_l5e5 5e-4 128 1.0 1e-5 1 5e-5
launch "${GPU_Q6:-7}" q6_h128_ps_manual_l1e4 5e-4 128 1.0 1e-5 1 1e-4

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
python scripts/finetune/copartner_replace_refine/collect_nasa_copartner_replace_refine.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Started PIDs:"
cat "${PID_FILE}"
echo "Logs: ${LOG_DIR}"
echo "Watcher: ${watcher_log}"

