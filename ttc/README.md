# GeoPT TTLC

TTLC adds an optional inference-time refinement step on top of a trained GeoPT checkpoint.

## Latent Definition

The current TTLC mode uses hidden anchors from the penultimate GeoPT hidden field:

- select `M` anchor points from `H_penultimate`
- flatten anchor hidden states into the latent `z0`
- optimize `z = z0 + B @ alpha`

To decode a corrected latent, TTLC reshapes the corrected anchor hidden states, interpolates the hidden correction back to all points, and reuses the frozen last block:

- `H_anchor = H0_anchor + reshape(B @ alpha)`
- `DeltaH = interp(H_anchor - H0_anchor)`
- `pred = final_block(H0 + DeltaH)`

This keeps the backbone frozen and avoids changing the default GeoPT training path.

## Supported Tasks

- NASA-CRM
- DTCHull

## Offline Basis Extraction

```bash
bash scripts/run_ttc_extract_nasa.sh
```

## TTC Evaluation

```bash
bash scripts/run_ttc_eval_nasa.sh
```

`alpha = 0` is the exact no-op baseline, so TTLC can always be disabled by setting `--ttc_steps 0`.

DTCHull can be evaluated with:

```bash
bash scripts/run_ttc_extract_hull.sh
bash scripts/run_ttc_eval_hull.sh
```

Hidden-anchor TTLC uses:

- `ttlc_mode=hidden_anchor`
- `ttlc_anchor_count=64`
- `ttlc_interp_k=4`

The basis filenames are intentionally separate from the earlier case-mean prototype:

```bash
./ttc_basis/nasa_hidden_anchor_rank16.pt
./ttc_basis/hull_hidden_anchor_rank16.pt
```

The old case-mean basis files should not be reused with the new mode.
