# Crash PatchSpectral Rescue Round 2

This round keeps the new crash best practice fixed:

- `PatchSpectral`
- `patch_spectral_output_mode=output_residual`
- `crash_prompt_mode=impact_hybrid`
- no condition adapter
- no angle head
- `lr=1e-3`

and only sweeps a few local PatchSpectral design knobs around the current `a1`
winner.

Variants:

- `b0_a1_l3`: inject at layer `3`
- `b1_a1_l5`: inject at layer `5`
- `b2_a1_l34`: inject at layers `3,4`
- `b3_a1_k8_topk2`: smaller local patch and tighter hotspot pooling
- `b4_a1_k32_c8192_topk8`: larger local patch and broader hotspot pooling
- `b5_a1_gate09`: stronger gate initialization
- `b6_a1_lambda0`: remove patch coefficient regularization
- `b7_a1_perp01`: make patch ordering more stream-aligned (`crash_perp_weight=0.1`)
