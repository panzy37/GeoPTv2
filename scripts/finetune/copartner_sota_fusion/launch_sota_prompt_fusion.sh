#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/panziyu/GeoPTv2/GeoPT}"
cd "${REPO_ROOT}"

OUT_DIR="${REPO_ROOT}/analysis/copartner_sota_fusion"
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

run_aircraft_l56() {
  local gpu="$1"
  run_python run.py \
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
    --learnable_dynamics_hidden 64 \
    --use_learnable_prompt_fusion 1 \
    --learnable_prompt_fusion_hidden 32 \
    --use_direction_aux_loss 1 \
    --direction_aux_weight 1.0 \
    --use_condition_adapter 0 \
    --use_patch_spectral_adapter 1 \
    --patch_spectral_train_mode joint_finetune \
    --patch_spectral_output_mode hidden \
    --patch_spectral_use_gate 1 \
    --patch_spectral_gate_hidden 64 \
    --patch_spectral_gate_init 0.5 \
    --patch_spectral_layers 5,6 \
    --patch_spectral_k 16 \
    --patch_spectral_hidden 64 \
    --patch_spectral_z_dim 64 \
    --patch_spectral_knn_chunk 512 \
    --patch_spectral_candidate_size 4096 \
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
    --lr 5e-4 \
    --max_grad_norm 1.0 \
    --eval 0 \
    --save_name craft_geopt_8layers_surface_patchspectral_gated_fusion_l56_learnabledyn_fusion \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

run_dtchull_l0() {
  local gpu="$1"
  run_python run.py \
    --gpu "${gpu}" \
    --data_path ./dtchull_npys \
    --loader DTCHull \
    --task GeoPT_finetune \
    --dynamics hull \
    --seed 42 \
    --prompt_mode manual \
    --use_learnable_dynamics_prompt 1 \
    --learnable_dynamics_hidden 64 \
    --use_learnable_prompt_fusion 1 \
    --learnable_prompt_fusion_hidden 32 \
    --use_direction_aux_loss 1 \
    --direction_aux_weight 1.5 \
    --use_condition_adapter 0 \
    --use_patch_spectral_adapter 1 \
    --patch_spectral_train_mode joint_finetune \
    --patch_spectral_output_mode hidden \
    --patch_spectral_use_gate 1 \
    --patch_spectral_gate_hidden 64 \
    --patch_spectral_gate_init 0.5 \
    --patch_spectral_layers 0 \
    --patch_spectral_k 16 \
    --patch_spectral_hidden 64 \
    --patch_spectral_z_dim 64 \
    --patch_spectral_knn_chunk 512 \
    --patch_spectral_candidate_size 4096 \
    --patch_spectral_surface_eps 1e-6 \
    --patch_spectral_waterline 0.0 \
    --patch_spectral_hull_stream_weight 1.0 \
    --patch_spectral_hull_waterline_weight 0.5 \
    --patch_spectral_hull_perp_weight 0.5 \
    --lambda_patch_spectral 1e-4 \
    --geotype unstructured \
    --space_dim 3 \
    --fun_dim 11 \
    --out_dim 4 \
    --normalize 1 \
    --model Transolver \
    --n_hidden 256 \
    --n_heads 8 \
    --n_layers 8 \
    --mlp_ratio 2 \
    --slice_num 32 \
    --ntrain 100 \
    --ntest 20 \
    --batch-size 1 \
    --epochs "${EPOCHS:-200}" \
    --lr 5e-4 \
    --max_grad_norm 1.0 \
    --eval 0 \
    --save_name hull_geopt_8layers_patchspectral_gated_fusion_l0_learnabledyn_fusion \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

run_nasa_l3() {
  local gpu="$1"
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
    --use_learnable_prompt_fusion 1 \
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
    --save_name nasa_geopt_8layers_patchspectral_adapterbasic_hidden_fusion_l3_learnabledyn_fusion \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

run_crash_f2() {
  local gpu="$1"
  run_python run.py \
    --gpu "${gpu}" \
    --data_path ./car_crash_npys \
    --loader Car_Crash \
    --task GeoPT_finetune \
    --dynamics crash \
    --seed 42 \
    --prompt_mode manual \
    --crash_prompt_mode impact_hybrid \
    --crash_sampling_mode random \
    --crash_sampling_size 100000 \
    --crash_dynamic_sampling 1 \
    --crash_dynamic_views 11 \
    --crash_online_resample 1 \
    --crash_online_cycle_shift 37123 \
    --use_learnable_dynamics_prompt 1 \
    --learnable_dynamics_hidden 64 \
    --use_learnable_prompt_fusion 1 \
    --learnable_prompt_fusion_hidden 32 \
    --use_direction_aux_loss 0 \
    --use_crash_residual_ohem 1 \
    --crash_residual_ohem_ratio 0.2 \
    --crash_residual_ohem_weight 0.1 \
    --crash_residual_ohem_start_epoch 50 \
    --crash_residual_ohem_ramp_epochs 20 \
    --use_crash_soft_ohem 0 \
    --use_crash_frequency_loss 0 \
    --use_condition_adapter 0 \
    --use_crash_angle_head 0 \
    --use_patch_spectral_adapter 1 \
    --patch_spectral_train_mode joint_finetune \
    --patch_spectral_output_mode output_residual \
    --patch_spectral_use_gate 1 \
    --patch_spectral_gate_hidden 64 \
    --patch_spectral_gate_init 0.5 \
    --patch_spectral_layers 4 \
    --patch_spectral_k 32 \
    --patch_spectral_q_dim 6 \
    --patch_spectral_hidden 64 \
    --patch_spectral_z_dim 64 \
    --patch_spectral_knn_chunk 512 \
    --patch_spectral_candidate_size 8192 \
    --patch_spectral_crash_stream_weight 1.0 \
    --patch_spectral_crash_perp_weight 0.3 \
    --patch_spectral_topk_pool 8 \
    --patch_spectral_feature_mode basic \
    --lambda_patch_spectral 1e-4 \
    --geotype unstructured \
    --space_dim 3 \
    --fun_dim 11 \
    --out_dim 1 \
    --normalize 1 \
    --norm_type UnitTransformer \
    --use_intermediate_base_head 1 \
    --intermediate_base_layer 4 \
    --intermediate_base_hidden 128 \
    --intermediate_base_detach 0 \
    --intermediate_base_mode auxiliary \
    --intermediate_base_target label \
    --intermediate_base_zero_init 0 \
    --intermediate_base_extra_layers 2 \
    --intermediate_base_extra_target knn_smooth \
    --intermediate_base_extra_weight 0.05 \
    --intermediate_base_schedule cosine_decay \
    --intermediate_base_decay_start 150 \
    --lambda_intermediate_base 0.15 \
    --model Transolver \
    --n_hidden 256 \
    --n_heads 8 \
    --n_layers 8 \
    --mlp_ratio 2 \
    --slice_num 32 \
    --ntrain 100 \
    --ntest 30 \
    --batch-size 1 \
    --epochs "${EPOCHS:-200}" \
    --lr 1e-3 \
    --max_grad_norm 1.0 \
    --eval 0 \
    --save_name crash_patchspectral_rescue_f2_online_repartition_ohem_learnabledyn_fusion \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

run_logged() {
  local name="$1"
  local gpu="$2"
  local fn="$3"
  local log_path="${LOG_DIR}/${name}.log"
  echo "[$(date '+%F %T')] start ${name} on GPU ${gpu}" | tee -a "${LOG_DIR}/launch.log"
  if "${fn}" "${gpu}" > "${log_path}" 2>&1; then
    echo "[$(date '+%F %T')] done ${name}" | tee -a "${LOG_DIR}/launch.log"
  else
    local status=$?
    echo "[$(date '+%F %T')] failed ${name} status=${status}" | tee -a "${LOG_DIR}/launch.log"
    return "${status}"
  fi
}

(
  set +e
  run_logged aircraft_l56_learnabledyn_fusion "${GPU_A:-6}" run_aircraft_l56
  run_logged nasa_l3_learnabledyn_fusion "${GPU_A:-6}" run_nasa_l3
) > "${LOG_DIR}/gpu${GPU_A:-6}_worker.log" 2>&1 < /dev/null &
echo "$!" >> "${PID_FILE}"

(
  set +e
  run_logged dtchull_l0_learnabledyn_fusion "${GPU_B:-7}" run_dtchull_l0
  run_logged crash_f2_learnabledyn_fusion "${GPU_B:-7}" run_crash_f2
) > "${LOG_DIR}/gpu${GPU_B:-7}_worker.log" 2>&1 < /dev/null &
echo "$!" >> "${PID_FILE}"

cat > "${OUT_DIR}/drivaerml_status.txt" <<'EOF'
DrivAerML was not launched because /home/panziyu/GeoPTv2/GeoPT/drivAerml_npys is empty.
The user requested that server operations stay inside /home/panziyu/GeoPTv2/GeoPT, so this run does not use external DrivAerML paths.
EOF

watcher_log="${LOG_DIR}/auto_collect_after_finish.log"
nohup env PID_FILE="${PID_FILE}" REPO_ROOT="${REPO_ROOT}" bash -lc '
set -euo pipefail
cd "${REPO_ROOT}"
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
source /usr/opt/miniconda3/bin/activate
conda activate geopt
python scripts/finetune/copartner_sota_fusion/collect_sota_prompt_fusion.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Started workers:"
cat "${PID_FILE}"
echo "Logs: ${LOG_DIR}"
echo "Watcher: ${watcher_log}"
