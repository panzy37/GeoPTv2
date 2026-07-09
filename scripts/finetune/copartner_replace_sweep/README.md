# NASA Copartner Replace Sweep

This folder contains parameter sweeps around `nasa_copartner_replace`, where the
learnable local dynamics prompt replaces the manual prompt in the backbone.

The goal is to test whether the copartner replacement base can exceed the NASA
l3 PatchSpectral SOTA without changing existing SOTA scripts.

Outputs:

- Logs: `analysis/copartner_replace_sweep/nasa/logs/`
- Summary: `analysis/copartner_replace_sweep/nasa/nasa_copartner_replace_sweep_summary.{csv,md}`

