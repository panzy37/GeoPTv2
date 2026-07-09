# DtCHull Patch-Spectral Hidden Fusion Ablation

Runs DtCHull hidden-fusion position ablations with the same base settings as
`scripts/finetune/GeoPT_dtchull_patchspectral_gated.sh`.

Variants launched by default:

- Single hidden-fusion positions: `0`, `1`, `2`, `3`, `4`, `5`, `6`
- Late pair: `5,6`
- The existing default `4,6` checkpoint is included by the collector as `l46_existing`.

Run on the server:

```bash
cd /home/panziyu/GeoPTv2/GeoPT
bash scripts/finetune/dtchull_fusion_ablation/launch_dtchull_patchspectral_hidden_fusion_ablation.sh
```

Outputs:

- Logs: `analysis/dtchull_fusion_position_ablation/logs/`
- PIDs: `analysis/dtchull_fusion_position_ablation/pids.txt`
- Summary: `analysis/dtchull_fusion_position_ablation/fusion_position_ablation_summary.csv`
