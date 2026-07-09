# AirCraft Copartner + PatchSpectral Tune

Tune AirCraft experiments where the copartner learnable local dynamics prompt is
used as the base method and PatchSpectral is added on top.

Reference values:

- Standalone AirCraft PatchSpectral l56:
  `analysis/aircraft_fusion_position_ablation_mixed/logs/l56.log`
- Previous direct copartner fusion + PatchSpectral:
  `analysis/copartner_sota_fusion/logs/aircraft_l56_learnabledyn_fusion.log`

Outputs:

- Logs: `analysis/aircraft_copartner_patchspectral_tune/logs/`
- Summary: `analysis/aircraft_copartner_patchspectral_tune/aircraft_copartner_patchspectral_tune_summary.{csv,md}`

