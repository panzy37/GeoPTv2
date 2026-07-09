# Crash PatchSpectral Target-Scaling Sweep

This sweep keeps the current crash best PatchSpectral recipe fixed:

- `impact_hybrid`
- `output_residual`
- `patch_spectral_layers=4`
- `patch_spectral_k=32`
- `patch_spectral_candidate_size=8192`
- `patch_spectral_topk_pool=8`
- no condition adapter
- no angle head

and only changes the label scaling strategy so the model predicts a range-normalized
target instead of the current z-score style target.

Variants:

- `e0_b4_maxabs`: `y / max(|y|)`
- `e1_b4_minmax`: `(y - min) / (max - min)`
- `e2_b4_log1p_maxabs`: `log1p(y)` then `y / max`
- `e3_b4_log1p_minmax`: `log1p(y)` then min-max
