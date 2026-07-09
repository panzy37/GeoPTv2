# Crash PatchSpectral Label-Normalization Sweep

This sweep keeps the current crash best PatchSpectral recipe fixed:

- `impact_hybrid`
- `output_residual`
- `patch_spectral_layers=4`
- `patch_spectral_k=32`
- `patch_spectral_candidate_size=8192`
- `patch_spectral_topk_pool=8`
- no condition adapter
- no angle head

and only changes the target scaling / normalization strategy.

Variants:

- `d0_b4_nonorm`: no output normalization
- `d1_b4_gaussian`: `UnitGaussianNormalizer`
- `d2_b4_log1p_unit`: `log1p` target transform + `UnitTransformer`
- `d3_b4_sqrt_unit`: `sqrt` target transform + `UnitTransformer`
