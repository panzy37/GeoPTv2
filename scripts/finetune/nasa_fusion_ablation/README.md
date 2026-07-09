# NASA PatchSpectral Hidden-Fusion Ablation

This ablation uses the existing NASA `adapter_basic` hidden-fusion setup as the controlled base:

- `patch_spectral_output_mode=hidden`
- `patch_spectral_feature_mode=adapter_basic`
- `patch_spectral_transform=dct`
- `patch_spectral_low_freq_modes=6`
- `patch_spectral_q_dim=14`
- `lambda_patch_spectral=1e-4`
- `lr=5e-4`

Run:

```bash
cd /home/panziyu/GeoPTv2/GeoPT
bash scripts/finetune/nasa_fusion_ablation/launch_nasa_patchspectral_hidden_fusion_ablation.sh
```

Run on three selected free GPUs with per-GPU queues:

```bash
cd /home/panziyu/GeoPTv2/GeoPT
GPU_SLOT_A=0 GPU_SLOT_B=2 GPU_SLOT_C=3 bash scripts/finetune/nasa_fusion_ablation/launch_nasa_patchspectral_hidden_fusion_ablation_3gpu.sh
```

Collect:

```bash
cd /home/panziyu/GeoPTv2/GeoPT
source /usr/opt/miniconda3/bin/activate
conda activate geopt
python scripts/finetune/nasa_fusion_ablation/collect_nasa_fusion_ablation.py
cat analysis/nasa_fusion_position_ablation/fusion_position_ablation_summary.csv
```
