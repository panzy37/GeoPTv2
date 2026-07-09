#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/panziyu/GeoPTv2/GeoPT}"
cd "${REPO_ROOT}"

OUT_DIR="${REPO_ROOT}/analysis/aircraft_copartner_patchspectral_tune"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

run_one() {
  local gpu="$1"
  local suffix="$2"
  local prompt_mode="$3"
  local hidden="$4"
  local layers="$5"
  local patch_prompt_source="$6"
  local use_direction_aux="$7"
  local lr="$8"

  source /usr/opt/miniconda3/bin/activate base
  conda activate geopt

  local use_fusion=0
  local backbone_source=learnable
  if [[ "${prompt_mode}" == "fusion" ]]; then
    use_fusion=1
    backbone_source=auto
  fi

  python run.py \
    --gpu "${gpu}" \
    --data_path ./aircraft_npys \
    --loader AirCraft \
    --task GeoPT_finetune \
    --dynamics craft \
    --seed 42 \
    --prompt_mode manual \
    --craft_prompt_mode surface_aware \
    --craft_surface_incidence_scale 0.20 \
    --aircraft_surface_scalar streamwise \
    --aircraft_streamwise_scale 1.0 \
    --use_learnable_dynamics_prompt 1 \
    --learnable_dynamics_hidden "${hidden}" \
    --use_learnable_prompt_fusion "${use_fusion}" \
    --learnable_prompt_fusion_hidden 32 \
    --backbone_prompt_source "${backbone_source}" \
    --use_direction_aux_loss "${use_direction_aux}" \
    --direction_aux_weight 1.0 \
    --use_condition_adapter 0 \
    --use_patch_spectral_adapter 1 \
    --patch_spectral_train_mode joint_finetune \
    --patch_spectral_output_mode hidden \
    --patch_spectral_use_gate 1 \
    --patch_spectral_gate_hidden 64 \
    --patch_spectral_gate_init 0.5 \
    --patch_spectral_layers "${layers}" \
    --patch_spectral_k 16 \
    --patch_spectral_hidden 64 \
    --patch_spectral_z_dim 64 \
    --patch_spectral_knn_chunk 512 \
    --patch_spectral_candidate_size 4096 \
    --patch_spectral_prompt_source "${patch_prompt_source}" \
    --lambda_patch_spectral 1e-4 \
    --geotype unstructured \
    --space_dim 3 \
    --fun_dim 11 \
    --out_dim 6 \
    --normalize 1 \
    --model Transolver \
    --n_hidden 256 \
    --n_heads 8 \
    --n_layers 8 \
    --mlp_ratio 2 \
    --slice_num 32 \
    --ntrain 100 \
    --ntest 50 \
    --batch-size 1 \
    --epochs "${EPOCHS:-200}" \
    --lr "${lr}" \
    --max_grad_norm 1.0 \
    --eval 0 \
    --save_name "craft_copartner_patchspectral_tune_${suffix}" \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

launch() {
  local gpu="$1"
  local suffix="$2"
  local prompt_mode="$3"
  local hidden="$4"
  local layers="$5"
  local patch_prompt_source="$6"
  local use_direction_aux="$7"
  local lr="$8"
  local log_path="${LOG_DIR}/${suffix}.log"
  echo "[$(date '+%F %T')] start ${suffix} gpu=${gpu} mode=${prompt_mode} hidden=${hidden} layers=${layers} patch_prompt=${patch_prompt_source} dir=${use_direction_aux} lr=${lr}" | tee -a "${LOG_DIR}/launch.log"
  (
    set +e
    run_one "${gpu}" "${suffix}" "${prompt_mode}" "${hidden}" "${layers}" "${patch_prompt_source}" "${use_direction_aux}" "${lr}"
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

launch "${GPU_A1:-0}" a1_fusion_h128_l56_dir1 fusion 128 5,6 backbone 1 5e-4
launch "${GPU_A2:-1}" a2_fusion_h64_l56_dir0 fusion 64 5,6 backbone 0 5e-4
launch "${GPU_A3:-2}" a3_fusion_h64_l56_patchmanual_dir1 fusion 64 5,6 manual 1 5e-4
launch "${GPU_A4:-3}" a4_fusion_h128_l56_patchmanual_dir1 fusion 128 5,6 manual 1 5e-4
launch "${GPU_A5:-4}" a5_replace_h128_l56_patchmanual_dir1 replace 128 5,6 manual 1 5e-4
launch "${GPU_A6:-6}" a6_replace_h128_l56_patchlearnable_dir1 replace 128 5,6 learnable 1 5e-4
launch "${GPU_A7:-7}" a7_fusion_h64_l46_patchmanual_dir1 fusion 64 4,6 manual 1 5e-4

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
python scripts/finetune/aircraft_copartner_patchspectral_tune/collect_aircraft_copartner_patchspectral_tune.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Started PIDs:"
cat "${PID_FILE}"
echo "Logs: ${LOG_DIR}"
echo "Watcher: ${watcher_log}"

