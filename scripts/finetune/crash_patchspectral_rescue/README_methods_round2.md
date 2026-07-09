# Crash PatchSpectral Method Trials Round 2

This sweep keeps the current crash best `b4` configuration fixed and only changes
how the patch residual is rescaled before it is added to the output.

Variants:

- `g0_b4_casescale`:
  learn a case-level residual scale from pooled patch features and condition
- `g1_b4_hotspotscale`:
  learn a pointwise hotspot residual scale from patch features and hidden states
- `g2_b4_casescale_hotspotscale`:
  combine both scales
