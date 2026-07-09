# Crash PatchSpectral Method Trials

This sweep keeps the current crash best recipe fixed:

- `impact_hybrid`
- `output_residual`
- `patch_spectral_layers=4`
- `patch_spectral_k=32`
- `patch_spectral_candidate_size=8192`
- `patch_spectral_topk_pool=8`
- `UnitTransformer`

and only changes the PatchSpectral method itself.

Variants:

- `f0_b4_impactgeom_q8`:
  stronger crash q with stream position, perpendicular radius, aligned normal response, and prompt extra
- `f1_b4_impactprompt_q10`:
  stronger crash q with full local vectors plus impact-aware geometry
- `f2_b4_impactprompt_streamknn_q10`:
  same as above, but sort crash neighbors by streamwise position after impact-aware KNN
