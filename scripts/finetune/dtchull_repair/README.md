# DTCHull Repair Experiments

This folder runs a small targeted repair sweep after the first coauthor + PatchSpectral DTCHull sweep failed to beat standalone PatchSpectral l0.

Variants:

- `r1`: coauthor fusion with hidden128, l0 PatchSpectral, no direction auxiliary loss, lower learning rate, stronger initial PatchSpectral gate.
- `r2`: coauthor fusion with hidden128, l0 PatchSpectral, no direction auxiliary loss, plus the light DTCHull wall/global physics regularizer.
- `r3`: variational prompt field plus l0 PatchSpectral, to test the strongest known DTCHull prompt family with the spectral adapter.
