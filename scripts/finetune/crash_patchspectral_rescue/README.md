# Crash PatchSpectral Rescue Sweep

Runs four crash-focused PatchSpectral rescue experiments on GPUs `0-3`.

Variants:

- `a0_plain_outres_l4_lr1e3`:
  plain GeoPT + PatchSpectral `output_residual`
- `a1_plain_outres_l4_impact_lr1e3`:
  `a0` + `crash_prompt_mode=impact_hybrid`
- `a2_adapter_outres_l4_impact_lr1e3`:
  `a1` + condition adapter with `compact_enhanced`
- `a3_adapter_outres_l4_impact_angle_lr1e3`:
  `a2` + crash angle head

Run:

```bash
cd /home/panziyu/GeoPTv2/GeoPT
bash scripts/finetune/crash_patchspectral_rescue/launch_crash_patchspectral_rescue_4gpu.sh
```

Outputs:

- Logs: `analysis/crash_patchspectral_rescue/logs/`
- PIDs: `analysis/crash_patchspectral_rescue/pids.txt`
- Summary: `analysis/crash_patchspectral_rescue/crash_patchspectral_rescue_summary.csv`
