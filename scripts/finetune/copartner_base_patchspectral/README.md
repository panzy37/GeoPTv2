# Copartner Base + PatchSpectral

This folder keeps a separate experiment path for testing PatchSpectral on top of
the copartner learnable local dynamics prompt method. It does not overwrite the
existing SOTA scripts or checkpoints.

## Main idea

- `copartner_replace`: use the learnable dynamics prompt as the backbone prompt.
- `copartner_replace_patchspectral`: add PatchSpectral to `copartner_replace`.
- `copartner_fusion`: fuse manual and learnable dynamics prompts in the backbone.
- `copartner_fusion_patchspectral`: add PatchSpectral to `copartner_fusion`.

This answers a different question from direct SOTA fusion:

> If the copartner prompt is treated as the base method, can PatchSpectral further
> improve it?

## NASA launch

```bash
cd /home/panziyu/GeoPTv2/GeoPT
bash scripts/finetune/copartner_base_patchspectral/launch_nasa_copartner_base_patchspectral.sh
```

Outputs:

- Logs: `analysis/copartner_base_patchspectral/nasa/logs/`
- Summary: `analysis/copartner_base_patchspectral/nasa/nasa_copartner_base_patchspectral_summary.{csv,md}`

