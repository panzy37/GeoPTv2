# NASA Copartner Replace Refine

Second-round refinement based on the best first-round result:
`r3_hidden128`.

The experiments keep the backbone prompt source as `learnable` and test:

- small optimizer changes around hidden=128;
- larger learnable prompt capacity;
- PatchSpectral added back with the spectral branch conditioned on the manual
  prompt, so the learnable prompt replacement does not directly drive the local
  spectral coordinate construction.

Outputs:

- Logs: `analysis/copartner_replace_refine/nasa/logs/`
- Summary: `analysis/copartner_replace_refine/nasa/nasa_copartner_replace_refine_summary.{csv,md}`

