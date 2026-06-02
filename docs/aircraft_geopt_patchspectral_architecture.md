# AirCraft GeoPT And PatchSpectral Architecture

## 1. GeoPT AirCraft Baseline

![GeoPT baseline architecture](geopt_baseline_architecture.svg.png)

Source SVG:

[geopt_baseline_architecture.svg](geopt_baseline_architecture.svg)

## 2. GeoPT With PatchSpectral Gated Fusion

![PatchSpectral architecture](patchspectral_architecture.svg.png)

Source SVG:

[patchspectral_architecture.svg](patchspectral_architecture.svg)

## 3. Transolver Layer Detail

![Transolver layer architecture](transolver_layer_architecture.svg.png)

Source SVG:

[transolver_layer_architecture.svg](transolver_layer_architecture.svg)

Notes:

```text
Baseline figure:
Layer details before the backbone are omitted, and Layers 1-8 are compressed into one GeoPT / Transolver Backbone block.

PatchSpectral figure:
The main backbone is shown vertically from Layer 1 to Layer 8.
patch_spectral_layers = 4,6 uses zero-based Transolver block indices, so fusion is shown after Layer 5 and Layer 7 in the 1-8 drawing.
```
