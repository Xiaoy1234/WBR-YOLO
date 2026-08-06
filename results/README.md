# Derived results

These files are derived from the VisDrone2019-DET experiments reported in the manuscript. They contain no VisDrone images or annotations.

## Main files

- `canonical_3seed.csv`: three-seed means and sample standard deviations for the core models.
- `canonical_testdev.csv`: seed-42 test-dev metrics, size-stratified AP, and per-class AP.
- `canonical_pairs.csv`: seed-42 sequence-paired differences and 95% bootstrap intervals.
- `complexity_gflops.csv`: parameters, cumulative GFLOPs at 1280 pixels, and RTX 3090 batch-1 throughput.
- `strata_pairs.csv` and `strata_seqs.csv`: scene-stratified paired analysis.
- `eval_metrics.csv`: evaluator outputs collected across completed runs.
- `diagnostics/`: class, seed, transfer, scalar, and inference-time knockout summaries.

## Legacy run identifiers

The experimental runs were completed before the manuscript term WBR was locked. Therefore `fsca` remains in immutable run identifiers:

| Internal identifier | Manuscript name |
|---|---|
| `V01_baseline` | YOLO11m |
| `V02_p2` | YOLO11m-P2 |
| `V12_fsca` | WBR-YOLO |
| `V17_fsca_noband` | fixed-scaling WBR |
| `V21_fsca_nop2` | WBR at P3 without P2 |

This mapping changes labels only; it does not alter the archived numeric results.
