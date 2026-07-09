#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${SAVE_SUFFIX:-}" ]]; then
  echo "SAVE_SUFFIX is required" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

cd "${REPO_ROOT}"

source /usr/opt/miniconda3/bin/activate
conda activate geopt

python run.py \
--gpu "${GPU:-0}" \
--data_path ./car_crash_npys \
--loader Car_Crash \
--task GeoPT_finetune \
--dynamics crash \
--seed "${SEED:-42}" \
--crash_sampling_mode "${CRASH_SAMPLING_MODE:-random}" \
--crash_sampling_size "${CRASH_SAMPLING_SIZE:-100000}" \
--crash_sampling_hotspot_quantile "${CRASH_SAMPLING_HOTSPOT_QUANTILE:-0.95}" \
--crash_sampling_focus_ratio "${CRASH_SAMPLING_FOCUS_RATIO:-0.7}" \
--crash_dynamic_sampling "${CRASH_DYNAMIC_SAMPLING:-1}" \
--crash_dynamic_views "${CRASH_DYNAMIC_VIEWS:-11}" \
--crash_online_resample "${CRASH_ONLINE_RESAMPLE:-1}" \
--crash_online_cycle_shift "${CRASH_ONLINE_CYCLE_SHIFT:-37123}" \
--crash_sampling_spatial_ratio "${CRASH_SAMPLING_SPATIAL_RATIO:-0.5}" \
--crash_sampling_stratified_hotspot_ratio "${CRASH_SAMPLING_STRATIFIED_HOTSPOT_RATIO:-0.25}" \
--crash_sampling_grid_resolution "${CRASH_SAMPLING_GRID_RESOLUTION:-64}" \
--crash_target_transform "${CRASH_TARGET_TRANSFORM:-none}" \
--crash_target_eps "${CRASH_TARGET_EPS:-1e-6}" \
--use_crash_residual_ohem "${USE_CRASH_RESIDUAL_OHEM:-1}" \
--crash_residual_ohem_ratio "${CRASH_RESIDUAL_OHEM_RATIO:-0.2}" \
--crash_residual_ohem_weight "${CRASH_RESIDUAL_OHEM_WEIGHT:-0.1}" \
--crash_residual_ohem_start_epoch "${CRASH_RESIDUAL_OHEM_START_EPOCH:-50}" \
--crash_residual_ohem_ramp_epochs "${CRASH_RESIDUAL_OHEM_RAMP_EPOCHS:-20}" \
--use_crash_soft_ohem "${USE_CRASH_SOFT_OHEM:-0}" \
--crash_soft_ohem_weight "${CRASH_SOFT_OHEM_WEIGHT:-0.1}" \
--crash_soft_ohem_power "${CRASH_SOFT_OHEM_POWER:-1.5}" \
--crash_soft_ohem_max_weight "${CRASH_SOFT_OHEM_MAX_WEIGHT:-5.0}" \
--use_crash_frequency_loss "${USE_CRASH_FREQUENCY_LOSS:-0}" \
--crash_frequency_loss_weight "${CRASH_FREQUENCY_LOSS_WEIGHT:-0.05}" \
--crash_frequency_loss_centers "${CRASH_FREQUENCY_LOSS_CENTERS:-4096}" \
--crash_frequency_loss_start_epoch "${CRASH_FREQUENCY_LOSS_START_EPOCH:-50}" \
--crash_frequency_loss_ramp_epochs "${CRASH_FREQUENCY_LOSS_RAMP_EPOCHS:-20}" \
--prompt_mode manual \
--crash_prompt_mode "${CRASH_PROMPT_MODE:-impact_hybrid}" \
--use_learnable_dynamics_prompt "${USE_LEARNABLE_DYNAMICS_PROMPT:-1}" \
--learnable_dynamics_hidden "${LEARNABLE_DYNAMICS_HIDDEN:-64}" \
--use_learnable_prompt_fusion "${USE_LEARNABLE_PROMPT_FUSION:-1}" \
--learnable_prompt_fusion_hidden "${LEARNABLE_PROMPT_FUSION_HIDDEN:-32}" \
--backbone_prompt_source "${BACKBONE_PROMPT_SOURCE:-fused}" \
--use_direction_aux_loss "${USE_DIRECTION_AUX:-0}" \
--direction_aux_weight "${DIRECTION_AUX_WEIGHT:--1.0}" \
--use_condition_adapter "${USE_CONDITION_ADAPTER:-0}" \
--condition_feature_mode "${CONDITION_FEATURE_MODE:-basic}" \
--adapter_hidden_dim 128 \
--adapter_layers "${ADAPTER_LAYERS:-4,6}" \
--adapter_mode residual \
--adapter_conditioning flat \
--freeze_backbone_epochs 20 \
--partial_unfreeze_epochs 40 \
--partial_unfreeze_last_k 4 \
--lambda_adapter 0.0 \
--use_crash_angle_head "${USE_CRASH_ANGLE_HEAD:-0}" \
--crash_angle_head_hidden 64 \
--crash_angle_bucket_deg 10 \
--crash_angle_bucket_embed_dim 16 \
--use_patch_spectral_adapter 1 \
--patch_spectral_train_mode joint_finetune \
--patch_spectral_output_mode "${PATCH_OUTPUT_MODE:-output_residual}" \
--patch_spectral_prompt_source "${PATCH_PROMPT_SOURCE:-manual_detached}" \
--patch_spectral_use_gate "${PATCH_USE_GATE:-1}" \
--patch_spectral_gate_hidden "${PATCH_GATE_HIDDEN:-64}" \
--patch_spectral_gate_init "${PATCH_GATE_INIT:-0.5}" \
--patch_spectral_use_case_scale "${PATCH_USE_CASE_SCALE:-0}" \
--patch_spectral_case_scale_hidden "${PATCH_CASE_SCALE_HIDDEN:-32}" \
--patch_spectral_use_hotspot_scale "${PATCH_USE_HOTSPOT_SCALE:-0}" \
--patch_spectral_hotspot_scale_hidden "${PATCH_HOTSPOT_SCALE_HIDDEN:-32}" \
--patch_spectral_use_hotspot_mask "${PATCH_USE_HOTSPOT_MASK:-0}" \
--patch_spectral_hotspot_mask_hidden "${PATCH_HOTSPOT_MASK_HIDDEN:-32}" \
--patch_spectral_hotspot_mask_init "${PATCH_HOTSPOT_MASK_INIT:-0.9}" \
--patch_spectral_layers "${PATCH_LAYERS:-4}" \
--patch_spectral_k "${PATCH_K:-32}" \
--patch_spectral_secondary_k "${PATCH_SECONDARY_K:-0}" \
--patch_spectral_q_dim "${PATCH_Q_DIM:-6}" \
--patch_spectral_hidden "${PATCH_HIDDEN:-64}" \
--patch_spectral_z_dim "${PATCH_Z_DIM:-64}" \
--patch_spectral_knn_chunk "${PATCH_KNN_CHUNK:-512}" \
--patch_spectral_candidate_size "${PATCH_CANDIDATE_SIZE:-8192}" \
--patch_spectral_crash_stream_weight "${PATCH_STREAM_WEIGHT:-1.0}" \
--patch_spectral_crash_perp_weight "${PATCH_PERP_WEIGHT:-0.3}" \
--patch_spectral_crash_knn_normal_weight "${PATCH_CRASH_KNN_NORMAL_WEIGHT:-0.0}" \
--patch_spectral_topk_pool "${PATCH_TOPK_POOL:-8}" \
--patch_spectral_feature_mode "${PATCH_FEATURE_MODE:-basic}" \
--lambda_patch_spectral "${PATCH_LAMBDA:-1e-4}" \
--geotype unstructured \
--space_dim 3 \
--fun_dim 11 \
--out_dim 1 \
--normalize "${NORMALIZE:-1}" \
--norm_type "${NORM_TYPE:-UnitTransformer}" \
--use_intermediate_base_head "${USE_INTERMEDIATE_BASE_HEAD:-1}" \
--intermediate_base_layer "${INTERMEDIATE_BASE_LAYER:-4}" \
--intermediate_base_hidden "${INTERMEDIATE_BASE_HIDDEN:-128}" \
--intermediate_base_detach "${INTERMEDIATE_BASE_DETACH:-0}" \
--intermediate_base_mode "${INTERMEDIATE_BASE_MODE:-auxiliary}" \
--intermediate_base_target "${INTERMEDIATE_BASE_TARGET:-label}" \
--intermediate_base_zero_init "${INTERMEDIATE_BASE_ZERO_INIT:-0}" \
--intermediate_base_extra_layers "${INTERMEDIATE_BASE_EXTRA_LAYERS:-2}" \
--intermediate_base_extra_target "${INTERMEDIATE_BASE_EXTRA_TARGET:-knn_smooth}" \
--intermediate_base_extra_weight "${INTERMEDIATE_BASE_EXTRA_WEIGHT:-0.05}" \
--use_intermediate_hotspot_aux "${USE_INTERMEDIATE_HOTSPOT_AUX:-0}" \
--lambda_intermediate_hotspot "${LAMBDA_INTERMEDIATE_HOTSPOT:-0.0}" \
--intermediate_base_schedule "${INTERMEDIATE_BASE_SCHEDULE:-cosine_decay}" \
--intermediate_base_decay_start "${INTERMEDIATE_BASE_DECAY_START:-150}" \
--lambda_intermediate_base "${LAMBDA_INTERMEDIATE_BASE:-0.15}" \
--lambda_intermediate_residual "${LAMBDA_INTERMEDIATE_RESIDUAL:-0.0}" \
--use_ema "${USE_EMA:-0}" \
--ema_decay "${EMA_DECAY:-0.999}" \
--ema_start_epoch "${EMA_START_EPOCH:-150}" \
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
--lr "${LR:-1e-3}" \
--max_grad_norm 1.0 \
--eval 0 \
--save_name "crash_copartner_patchspectral_tune_${SAVE_SUFFIX}" \
--finetune 1 \
--finetune_name GeoPT_8layers
