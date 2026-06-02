# GeoPT Condition Adapter

This repository keeps the original downstream 4-channel GeoPT prompt path unchanged and adds an optional zero-init condition adapter for fine-tuning.

An optional zero-init output residual head can also be enabled on top of the adapter baseline:

- `y = y_base + Delta y`
- `Delta y` is zero-initialized at step 0, so the initial prediction is exactly the baseline output.

An optional local condition-consistency regularizer can also be added during training:

- sample a small perturbed condition `S + delta`
- keep the geometry fixed
- penalize large changes in pooled hidden state and/or output

## What It Does

- Preserves the existing manual prompt path.
- Packs extra condition channels into a per-point feature tensor:
  - `prompt_4d`
  - `normal`
  - `curvature`
  - `phase`
  - `bc_type`
  - repeated case-level condition
- Supports two packing modes:
  - `basic`: the original lightweight feature set
  - `enhanced`: task-specific geometry-aware features for NASA-CRM and DTCHull
- Supports two adapter routing modes:
  - `flat`: every injected layer receives the same packed condition tensor
  - `hierarchical`: shallow / middle / deep layers receive different condition subsets
- Injects zero-initialized residual adapters after selected backbone blocks:
  - `h_{l+1} = h_{l+1} + Adapter_l(cond_feats)`

Because the final projection layer inside each adapter is zero-initialized, enabling the adapter starts from the original GeoPT behavior.

## First-Version Support

- NASA-CRM
- DTCHull
- AirCraft
- Car-Crash

For unsupported or missing features, the implementation fills zeros and leaves a TODO-friendly extension point for future datasets.

## How To Enable

Example:

```bash
python run.py \
  --task GeoPT_finetune \
  --dynamics nasa \
  --use_condition_adapter 1 \
  --condition_feature_mode basic \
  --use_output_residual 1 \
  --output_residual_hidden 128 \
  --adapter_hidden_dim 128 \
  --adapter_layers 0,2,4,6 \
  --freeze_backbone_epochs 20 \
  --partial_unfreeze_epochs 40 \
  --partial_unfreeze_last_k 4
```

Hierarchical routing example:

```bash
python run.py \
  --task GeoPT_finetune \
  --dynamics nasa \
  --use_condition_adapter 1 \
  --adapter_conditioning hierarchical \
  --adapter_layers 0,2,4,6 \
  --hierarchical_adapter_roles 0:local_prompt,2:prompt,4:prompt,6:prompt_global
```

In hierarchical mode the grouped condition subsets are:

- `local`: `[coords, sdf, normal, curvature, phase, bc_type]`
- `prompt`: original GeoPT `prompt_4d`
- `global`: repeated case-level condition

By default, roles are assigned automatically from shallow to deep as:

- early layers: `local_prompt`
- middle layers: `prompt`
- late layers: `prompt_global`

Flat adapter with local condition consistency:

```bash
python run.py \
  --task GeoPT_finetune \
  --dynamics nasa \
  --use_condition_adapter 1 \
  --adapter_conditioning flat \
  --condition_feature_mode basic \
  --use_condition_consistency 1 \
  --condition_consistency_weight 1e-4 \
  --condition_consistency_noise_scale 0.02 \
  --condition_consistency_target latent
```

Hierarchical adapter with local condition consistency:

```bash
python run.py \
  --task GeoPT_finetune \
  --dynamics hull \
  --use_condition_adapter 1 \
  --adapter_conditioning hierarchical \
  --condition_feature_mode basic \
  --use_condition_consistency 1 \
  --condition_consistency_weight 1e-4 \
  --condition_consistency_noise_scale 0.02 \
  --condition_consistency_target latent
```

## Notes

- Pretraining code is unchanged.
- Backbone architecture is unchanged when the adapter is disabled.
- Existing fine-tuning scripts continue to work with `--use_condition_adapter 0`.
- Existing adapter checkpoints stay compatible when `--condition_feature_mode basic`.
- The flat adapter baseline remains unchanged when `--adapter_conditioning flat`.
- Condition consistency is train-time only and stays fully disabled unless `--use_condition_consistency 1`.
