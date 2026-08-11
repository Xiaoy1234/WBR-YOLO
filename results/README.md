# Derived results

These files are derived from the VisDrone2019-DET experiments reported in the manuscript. They contain no VisDrone images or annotations.

## Main files

- `core_3seed_testdev_maxdets100.csv`: authoritative full-precision maxDets=100
  point estimates for the four core configurations across matched seeds 1, 2,
  and 42; this is the input to `scripts/empirical_resolution.py`.
- `canonical_3seed.csv`: exact three-seed means and sample standard deviations
  for all four core models, followed by retained supplementary single-seed rows;
  their SD fields are blank because sample SD is undefined when `n_seed=1`.
- `canonical_testdev.csv`: legacy detailed seed-42 subset with size-stratified
  and per-class AP; it is not the authoritative four-core coverage table.
- `core_paired_bootstrap_multimetric_n1000.csv` and its audit JSON: nine core
  sequence-paired comparisons for AP50-95, AP50, and AP_S using 1,000 shared
  resamples of 61 sequences.
- `canonical_pairs.csv`: older seed-42 paired-difference subset.
- `complexity_gflops.csv`: parameters, GFLOPs at 1280 pixels, and RTX 3090
  batch-one forward-only throughput (zero tensor, FP16 CUDA, 8 warm-up plus 40
  timed forwards, synchronized before/after; excludes pre/postprocessing and I/O).
  This is the archived table; the public benchmark defaults to
  `complexity_gflops_recomputed.csv` so a new machine does not overwrite it.
- `strata_pairs.csv` and `strata_seqs.csv`: scene-stratified paired analysis.
- `eval_metrics.csv`: evaluator outputs collected across completed runs.
- `empirical_resolution.json`: matched-seed AP50-95 effects, sample dispersion,
  95% t-interval half-width, and exact conditional 80%-power MDE, with a source hash.
- `full_stats_selftest.json`: frozen-cache regression showing generalized COCO
  stats agree with stock maxDets=100 output and remain valid at maxDets=300,
  where stock `summarize()` emits a stale AP sentinel.
- `frozen_dual_metrics/`: valid shared-class-agnostic-cap maxDets=300 code-only
  comparison, sanitized reuse-only source, and independent baseline-s42
  end-to-end cross-check.
- `diagnostics/`: class, seed, transfer, scalar, and knockout summaries; read
  [`diagnostics/README.md`](diagnostics/README.md) before interpreting them.

## Empirical resolution audit

For V02 P2 minus V01 baseline at maxDets=100, the three paired AP50-95 effects are
+0.18, +0.36, and -1.37 percentage points. Their sample standard deviation is
0.950 pp, the two-sided 95% t-interval half-width is 2.360 pp (about 2.4 pp), and
the exact two-sided noncentral-t 80%-power conditional MDE is 3.101 pp (about
3.1 pp). An earlier normal-approximation value of 3.4 pp is superseded by the
exact 3.1 pp result. These values describe the resolving power of this three-seed design;
they are not a universal detection-performance floor.

## Legacy run identifiers

The experimental runs were completed before the manuscript term WBR was locked. Therefore `fsca` remains in immutable run identifiers:

| Internal identifier | Manuscript name |
|---|---|
| `V01_baseline` | YOLO11m |
| `V02_p2` | YOLO11m-P2 |
| `V08_mca` | P2+EMA-CA |
| `V12_fsca` | WBR-YOLO |
| `V13_fsca_nofreq` | spatial replacement of the frequency path |
| `V14_fsca_gate` | multiplicative-gating WBR ablation |
| `V15_fsca_hionly` | high-frequency-only WBR ablation |
| `V16_fsca_loonly` | low-frequency-only WBR ablation |
| `V17_fsca_noband` | fixed-scaling WBR |
| `V18_yolov8m` | YOLOv8m |
| `V19_yolov10m` | YOLOv10m |
| `V21_fsca_nop2` | WBR at P3 without P2 |
| `V22_rtdetr` | RT-DETR-L |

This mapping changes labels only; it does not alter the archived numeric results.
