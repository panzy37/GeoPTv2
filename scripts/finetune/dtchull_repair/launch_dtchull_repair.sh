#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/panziyu/GeoPTv2/GeoPT}"
cd "${REPO_ROOT}"

OUT_DIR="${REPO_ROOT}/analysis/dtchull_repair"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

run_one() {
  local gpu="$1"
  local suffix="$2"
  local mode="$3"
  local hidden="$4"
  local layers="$5"
  local direction_weight="$6"
  local lr="$7"
  local gate_init="$8"
  local use_phys="$9"
  local wall_weight="${10}"
  local global_weight="${11}"

  set --
  source /usr/opt/miniconda3/bin/activate
  conda activate geopt

  local use_direction_aux=1
  if [[ "${direction_weight}" == "0" || "${direction_weight}" == "0.0" ]]; then
    use_direction_aux=0
  fi

  local extra_args=()
  if [[ "${mode}" == "copartner" ]]; then
    extra_args+=(
      --prompt_mode manual
      --use_learnable_dynamics_prompt 1
      --learnable_dynamics_hidden "${hidden}"
      --use_learnable_prompt_fusion 1
      --learnable_prompt_fusion_hidden 32
      --backbone_prompt_source auto
      --use_direction_aux_loss "${use_direction_aux}"
      --direction_aux_weight "${direction_weight}"
      --patch_spectral_prompt_source manual
    )
  elif [[ "${mode}" == "variational" ]]; then
    extra_args+=(
      --prompt_mode manual
      --prompt_field_mode variational
      --prompt_field_solver graph_diffusion
      --prompt_anchor_count 160
      --prompt_graph_k 8
      --prompt_diffusion_lambda 0.4
      --prompt_interp_k 4
      --use_direction_aux_loss 0
      --patch_spectral_prompt_source manual
    )
  else
    echo "Unknown mode: ${mode}" >&2
    return 2
  fi

  if [[ "${use_phys}" == "1" ]]; then
    extra_args+=(
      --use_dtchull_physics 1
      --dtchull_wall_weight "${wall_weight}"
      --dtchull_global_weight "${global_weight}"
      --dtchull_surface_eps 1e-6
      --dtchull_global_min_points 32
      --dtchull_physics_warmup 20
    )
  fi

  python run.py \
    --gpu "${gpu}" \
    --data_path ./dtchull_npys \
    --loader DTCHull \
    --task GeoPT_finetune \
    --dynamics hull \
    --seed 42 \
    "${extra_args[@]}" \
    --use_condition_adapter 0 \
    --use_patch_spectral_adapter 1 \
    --patch_spectral_train_mode joint_finetune \
    --patch_spectral_output_mode hidden \
    --patch_spectral_use_gate 1 \
    --patch_spectral_gate_hidden 64 \
    --patch_spectral_gate_init "${gate_init}" \
    --patch_spectral_layers "${layers}" \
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
    --lr "${lr}" \
    --max_grad_norm 1.0 \
    --eval 0 \
    --save_name "hull_dtchull_repair_${suffix}" \
    --finetune 1 \
    --finetune_name GeoPT_8layers
}

launch() {
  local gpu="$1"
  local suffix="$2"
  local mode="$3"
  local hidden="$4"
  local layers="$5"
  local direction_weight="$6"
  local lr="$7"
  local gate_init="$8"
  local use_phys="$9"
  local wall_weight="${10}"
  local global_weight="${11}"
  local log_path="${LOG_DIR}/${suffix}.log"

  echo "[$(date '+%F %T')] start ${suffix} gpu=${gpu} mode=${mode} hidden=${hidden} layers=${layers} dir_w=${direction_weight} lr=${lr} gate=${gate_init} phys=${use_phys}" | tee -a "${LOG_DIR}/launch.log"
  (
    set +e
    run_one "${gpu}" "${suffix}" "${mode}" "${hidden}" "${layers}" "${direction_weight}" "${lr}" "${gate_init}" "${use_phys}" "${wall_weight}" "${global_weight}"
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

launch "${GPU_R1:-4}" r1_copartner_h128_l0_gate07_lr3e4_dir0 copartner 128 0 0.0 3e-4 0.7 0 0 0
launch "${GPU_R2:-6}" r2_copartner_h128_l0_phys_w5e3_g1e3 copartner 128 0 0.0 5e-4 0.5 1 5e-3 1e-3
launch "${GPU_R3:-7}" r3_variational_patchspectral_l0 variational 0 0 0.0 5e-4 0.5 0 0 0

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
python scripts/finetune/dtchull_repair/collect_dtchull_repair.py
' > "${watcher_log}" 2>&1 < /dev/null &

echo "Started PIDs:"
cat "${PID_FILE}"
echo "Logs: ${LOG_DIR}"
echo "Watcher: ${watcher_log}"
