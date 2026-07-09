#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${FUSION_LAYERS:-}" ]]; then
  echo "FUSION_LAYERS is required, e.g. FUSION_LAYERS=4,6" >&2
  exit 1
fi

if [[ -z "${SAVE_SUFFIX:-}" ]]; then
  echo "SAVE_SUFFIX is required, e.g. SAVE_SUFFIX=l46" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

cd "${REPO_ROOT}"

source /usr/opt/miniconda3/bin/activate
conda activate geopt

python run.py \
--gpu "${GPU:-0}" \
--data_path ./aircraft_npys \
--loader AirCraft \
--task GeoPT_finetune \
--dynamics craft \
--seed "${SEED:-42}" \
--prompt_mode manual \
--craft_prompt_mode surface_aware \
--craft_surface_incidence_scale 0.20 \
--aircraft_surface_scalar streamwise \
--aircraft_streamwise_scale 1.0 \
--use_condition_adapter 0 \
--use_patch_spectral_adapter 1 \
--patch_spectral_train_mode joint_finetune \
--patch_spectral_output_mode hidden \
--patch_spectral_use_gate 1 \
--patch_spectral_gate_hidden 64 \
--patch_spectral_gate_init 0.5 \
--patch_spectral_layers "${FUSION_LAYERS}" \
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
--lr "${LR:-5e-4}" \
--max_grad_norm 1.0 \
--eval 0 \
--save_name "craft_geopt_8layers_surface_patchspectral_gated_fusion_${SAVE_SUFFIX}" \
--finetune 1 \
--finetune_name GeoPT_8layers
