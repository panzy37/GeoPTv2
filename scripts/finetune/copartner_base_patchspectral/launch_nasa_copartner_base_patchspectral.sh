#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/panziyu/GeoPTv2/GeoPT}"
cd "${REPO_ROOT}"

OUT_DIR="${REPO_ROOT}/analysis/copartner_base_patchspectral/nasa"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

run_python() {
  local python_args=("$@")
  source /usr/opt/miniconda3/bin/activate base
  conda activate geopt
  python "${python_args[@]}"
}

run_nasa_base() {
  local gpu="$1"
  local save_name="$2"
  local use_fusion="$3"
  run_python run.py \
    --gpu "${gpu}" \
    --data_path ./nasa_npys \
    --loader NASA \
    --task GeoPT_finetune \
    --dynamics nasa \
    --seed 42 \
    --prompt_mode manual \
    --use_learnable_dynamics_prompt 1 \
    --learnable_dynamics_hidden 64 \
    --use_learnable_prompt_fusion "${use_fusion}" \
    --learnable_prompt_fusion_hidden 32 \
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
    --lr 5e-4 \
    --max_grad_norm 1.0 \
    --eval 0 \
    --save_name "${save_name}" \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

run_nasa_plus_patchspectral() {
  local gpu="$1"
  local save_name="$2"
  local use_fusion="$3"
  run_python run.py \
    --gpu "${gpu}" \
    --data_path ./nasa_npys \
    --loader NASA \
    --task GeoPT_finetune \
    --dynamics nasa \
    --seed 42 \
    --prompt_mode manual \
    --use_learnable_dynamics_prompt 1 \
    --learnable_dynamics_hidden 64 \
    --use_learnable_prompt_fusion "${use_fusion}" \
    --learnable_prompt_fusion_hidden 32 \
    --use_direction_aux_loss 0 \
    --use_condition_adapter 0 \
    --use_patch_spectral_adapter 1 \
    --patch_spectral_train_mode joint_finetune \
    --patch_spectral_output_mode hidden \
    --patch_spectral_feature_mode adapter_basic \
    --patch_spectral_transform dct \
    --patch_spectral_low_freq_modes 6 \
    --patch_spectral_layers 3 \
    --patch_spectral_k 16 \
    --patch_spectral_q_dim 14 \
    --patch_spectral_hidden 64 \
    --patch_spectral_z_dim 64 \
    --patch_spectral_knn_chunk 512 \
    --patch_spectral_candidate_size 8192 \
    --patch_spectral_nasa_stream_eta 0.5 \
    --lambda_patch_spectral 1e-4 \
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
    --lr 5e-4 \
    --max_grad_norm 1.0 \
    --eval 0 \
    --save_name "${save_name}" \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

run_logged() {
  local name="$1"
  local gpu="$2"
  local fn="$3"
  local save_name="$4"
  local use_fusion="$5"
  local log_path="${LOG_DIR}/${name}.log"
  echo "[$(date '+%F %T')] start ${name} gpu=${gpu} fusion=${use_fusion}" | tee -a "${LOG_DIR}/launch.log"
  if "${fn}" "${gpu}" "${save_name}" "${use_fusion}" > "${log_path}" 2>&1; then
    echo "[$(date '+%F %T')] done ${name}" | tee -a "${LOG_DIR}/launch.log"
  else
    local status=$?
    echo "[$(date '+%F %T')] failed ${name} status=${status}" | tee -a "${LOG_DIR}/launch.log"
    return "${status}"
  fi
}

(
  set +e
  run_logged nasa_copartner_replace "${GPU_REPLACE:-6}" run_nasa_base \
    nasa_copartner_replace 0
  run_logged nasa_copartner_replace_patchspectral "${GPU_REPLACE:-6}" run_nasa_plus_patchspectral \
    nasa_copartner_replace_patchspectral 0
) > "${LOG_DIR}/gpu${GPU_REPLACE:-6}_replace_worker.log" 2>&1 < /dev/null &
echo "$!" >> "${PID_FILE}"

(
  set +e
  run_logged nasa_copartner_fusion "${GPU_FUSION:-7}" run_nasa_base \
    nasa_copartner_fusion 1
  run_logged nasa_copartner_fusion_patchspectral "${GPU_FUSION:-7}" run_nasa_plus_patchspectral \
    nasa_copartner_fusion_patchspectral 1
) > "${LOG_DIR}/gpu${GPU_FUSION:-7}_fusion_worker.log" 2>&1 < /dev/null &
echo "$!" >> "${PID_FILE}"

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
python scripts/finetune/copartner_base_patchspectral/collect_nasa_copartner_base_patchspectral.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Started worker PIDs:"
cat "${PID_FILE}"
echo "Logs: ${LOG_DIR}"
echo "Watcher: ${watcher_log}"
