# AirCraft PatchSpectral Fusion-Position Ablation

This directory runs a controlled ablation for the AirCraft PatchSpectral hidden-fusion position.

All variants keep the same AirCraft PatchSpectral settings as the current best gated run and only change `--patch_spectral_layers`.

| Variant | `patch_spectral_layers` | Save name suffix | Purpose |
| --- | --- | --- | --- |
| `l0` | `0` | `fusion_l0` | Early-layer injection |
| `l2` | `2` | `fusion_l2` | Early-middle injection |
| `l4` | `4` | `fusion_l4` | Middle-layer injection |
| `l6` | `6` | `fusion_l6` | Late-layer injection |
| `l24` | `2,4` | `fusion_l24` | Middle two-layer injection |
| `l46` | `4,6` | `fusion_l46` | Current best late two-layer injection |

Run all six jobs:

```bash
cd /home/panziyu/GeoPTv2/GeoPT
bash scripts/finetune/aircraft_fusion_ablation/launch_all_aircraft_patchspectral_fusion_ablation.sh
```

Run the six complementary odd-index jobs:

```bash
cd /home/panziyu/GeoPTv2/GeoPT
bash scripts/finetune/aircraft_fusion_ablation/launch_odd_aircraft_patchspectral_fusion_ablation.sh
```

Run the five mixed-parity adjacent-pair jobs:

```bash
cd /home/panziyu/GeoPTv2/GeoPT
bash scripts/finetune/aircraft_fusion_ablation/launch_mixed_aircraft_patchspectral_fusion_ablation.sh
```

Logs:

```bash
tail -f analysis/aircraft_fusion_position_ablation/logs/l46.log
tail -f analysis/aircraft_fusion_position_ablation_odd/logs/l135.log
tail -f analysis/aircraft_fusion_position_ablation_mixed/logs/l56.log
```

Collect results after all jobs finish:

```bash
python scripts/finetune/aircraft_fusion_ablation/collect_aircraft_fusion_ablation.py
cat analysis/aircraft_fusion_position_ablation/fusion_position_ablation_summary.csv
```

Expected analysis:

- If `l4`/`l6` outperform `l0`/`l2`, the useful spectral correction is more effective after the backbone has formed mid/late physical representations.
- If `l46` outperforms single-layer variants, two-stage fusion is useful: layer 4 contributes local geometry/flow interaction and layer 6 contributes final field correction.
- If `l24` is below `l46`, the later fusion layer is important for translating spectral patch features into prediction-level correction.
