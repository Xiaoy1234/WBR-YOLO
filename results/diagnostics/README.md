# Diagnostics: provenance and interpretation limits

These files are exploratory diagnostics, not additional rows of the canonical
VisDrone test-dev comparison.

## Gamma readout

`gamma.json` contains direct reads of learned checkpoint parameters. It is a
descriptive parameter snapshot; it is not an AP evaluation and does not establish
that a particular band or pathway caused a performance change.

## Knockout files

`knockout_V12_fsca_s42_*.json` comes from the archived `stage_knockout` procedure
in `nmv-sod-yolo/scripts/diagnose_fsca.py`. The procedure evaluated the seed-42
checkpoint with Ultralytics internal metrics using:

- `data=VisDrone.yaml`, `split="val"`;
- input size 1280 and batch size 2; and
- the original, identity, or context-mean knockout state.

Values such as 0.3802 are therefore validation-split Ultralytics metrics. They are
not VisDrone test-dev pycocotools values and must not be compared directly with the
approximately 0.27 AP50-95 values in the canonical test-dev tables. The knockout is
single-seed and descriptive; it does not by itself support a causal mechanism claim
or identify a wavelet-specific benefit.

## Legacy seed-resolution estimate

The `mde` block in `seeds.json` is superseded. It combined a two-run training-log
dispersion estimate with a normal approximation and is not the matched three-seed
AP50-95 analysis. Use [`../empirical_resolution.json`](../empirical_resolution.json)
for the formal calculation based on seeds 1, 2, and 42.
