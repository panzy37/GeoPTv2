#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/panziyu/GeoPTv2/GeoPT}"
cd "${REPO_ROOT}"

OUT_DIR="${REPO_ROOT}/analysis/nasa_learnable_spectral_prompt"
LOG_DIR="${OUT_DIR}/logs"
PID_FILE="${OUT_DIR}/pids.txt"
VARIANT="c_learnable_backbone_learnable_spectral_parallel"
GPU="${GPU:-6}"

mkdir -p "${LOG_DIR}"

(
  set -euo pipefail
  echo "[$(date '+%F %T')] start ${VARIANT} on GPU ${GPU} backbone=learnable patch=learnable" | tee -a "${LOG_DIR}/launch.log"
  source /usr/opt/miniconda3/bin/activate base
  conda activate geopt
  python run.py \
    --gpu "${GPU}" \
    --data_path ./nasa_npys \
    --loader NASA \
    --task GeoPT_finetune \
    --dynamics nasa \
    --seed 42 \
    --prompt_mode manual \
    --use_learnable_dynamics_prompt 1 \
    --learnable_dynamics_hidden 64 \
    --use_learnable_prompt_fusion 0 \
    --backbone_prompt_source learnable \
    --patch_spectral_prompt_source learnable \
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
    --save_name "nasa_geopt_8layers_patchspectral_l3_${VARIANT}" \
    --finetune 1 \
    --finetune_name GeoPT_8layers
  echo "[$(date '+%F %T')] done ${VARIANT}" | tee -a "${LOG_DIR}/launch.log"
) > "${LOG_DIR}/${VARIANT}.log" 2>&1 < /dev/null &

echo "$!" >> "${PID_FILE}"
echo "Started ${VARIANT} PID $! on GPU ${GPU}"
