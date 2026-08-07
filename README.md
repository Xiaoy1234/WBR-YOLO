# WBR-YOLO

Official reproducibility package for the manuscript **"Stability Evaluation of the P2 Detection Head and Wavelet Band Reconstruction for High-Resolution UAV Small-Object Detection"**.

WBR-YOLO evaluates a stride-4 P2 detection head and a lightweight wavelet band reconstruction (WBR) module on VisDrone2019-DET. The repository is intended to reproduce the controlled YOLO11m comparisons reported in the manuscript, including matched-seed training, ablations, paired sequence-level evaluation, and computational-cost reporting.

## Scope and interpretation

The main conclusion is deliberately bounded: under the tested YOLO11m, VisDrone2019-DET, 1280-pixel, and evaluator settings, the P2 effect changes direction across seeds. WBR partly recovers the seed-42 P2 result but does not produce a stable net AP50-95 gain over the P2-free baseline across three matched seeds.

The source experiment directory used the internal identifier `FSCA` before the manuscript terminology was finalized. In the archived result files:

- `V01_baseline` = YOLO11m baseline
- `V02_p2` = YOLO11m-P2
- `V12_fsca` = WBR-YOLO
- `V17_fsca_noband` = fixed-scaling WBR ablation
- `V21_fsca_nop2` = WBR placed at P3 without P2

The identifiers are retained in `results/` to preserve provenance. The public code uses the manuscript term `WBR`.

## Repository contents

```text
WBR-YOLO/
├── configs/models/          # YOLO11m-P2, WBR, and ablation YAML files
├── results/                 # Derived tables and diagnostic summaries
├── scripts/
│   ├── train_visdrone.py    # Matched-seed training entry point
│   ├── seq_bootstrap.py     # Shared evaluation core (pycocotools + sequence bootstrap)
│   ├── eval_testdev.py      # Canonical test-dev metrics and three-seed aggregates
│   ├── paired_bootstrap.py  # Paired sequence-level bootstrap differences
│   ├── eval_strata.py       # Scene-stratified robustness analysis
│   └── aggregate_seeds.py   # Training-log aggregation across matched seeds
├── wbr_yolo/
│   ├── wbr.py               # WBR implementation
│   └── register.py          # Ultralytics 8.4.37 module registration
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

The VisDrone images and annotations are not redistributed. Obtain the dataset from the [official VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset) or allow Ultralytics to resolve `VisDrone.yaml`.

## Environment

The manuscript experiments used:

- Python 3.11
- PyTorch with CUDA
- Ultralytics 8.4.37
- NVIDIA RTX 3090, 24 GB
- input size 1280
- automatic mixed precision

Install PyTorch for the CUDA version available on the target machine, then run:

```bash
pip install -r requirements.txt
```

## Model construction check

```bash
python -c "import wbr_yolo; from ultralytics import YOLO; YOLO('configs/models/yolo11m-p2-wbr.yaml')"
```

## Matched-seed training

Run one configuration and seed:

```bash
python scripts/train_visdrone.py --model baseline --seed 42
python scripts/train_visdrone.py --model p2 --seed 42
python scripts/train_visdrone.py --model wbr --seed 42
```

Use seeds `1`, `2`, and `42` for the matched-seed comparison. The script fixes the main manuscript protocol: 150 epochs, patience 50, batch size 2, image size 1280, SGD, cosine learning-rate schedule, deterministic training, disk caching, and no multi-scale training or test-time augmentation.

## Evaluation

All reported test-dev numbers are produced by the scripts below under a single
pycocotools convention. `seq_bootstrap.py` holds the shared scoring and resampling
code; the other three import it, so there is one implementation of the mathematics.

```bash
# Point estimates, per-class AP, and three-seed mean +- sample SD
python scripts/eval_testdev.py --images /data/VisDrone/images/test --runs runs

# Paired sequence-level bootstrap differences between checkpoints
python scripts/paired_bootstrap.py --images /data/VisDrone/images/test --runs runs

# Scene-stratified robustness (density / luminance / object scale terciles)
python scripts/eval_strata.py --images /data/VisDrone/images/test

# Training-log aggregation: epochs, best epoch, between-seed dispersion
python scripts/aggregate_seeds.py --runs runs
```

**Sequence-level resampling.** VisDrone test-dev is 1,610 images drawn from 61 video
sequences, so adjacent frames are correlated and the effective sample size is the
number of sequences. Intervals are obtained by resampling sequences with replacement.
Note that this cannot be expressed through `COCOeval.params.imgIds`, which
de-duplicates its input and would silently turn the resample into a without-replacement
image subsample with intervals that are too narrow. `seq_bootstrap.map_on_positions`
therefore reimplements the pycocotools accumulate step so that repeated images are
counted repeatedly; `seq_bootstrap.self_check` verifies it reproduces the standard
`summarize()` value on the full set.

**Detection-count convention.** `--max-dets` controls the scoring limit. The
manuscript's main tables use the COCOeval default of 100. Predictions are cached with
300 detections per image, so any limit up to 300 can be rescored from cache without a
GPU:

```bash
python scripts/eval_testdev.py --images /data/VisDrone/images/test \
    --max-dets 300 --out results_maxdets300
```

**Two kinds of uncertainty.** `paired_bootstrap.py` intervals are conditional on the
fixed checkpoints being compared and quantify test-sequence sampling. Between-run
variation from retraining under a different seed is a separate quantity, reported as
the sample standard deviation in `eval_testdev.py`. The manuscript reports both
separately because they answer different questions; do not substitute one for the
other.

**Caching.** The first evaluation of a run writes its per-image predictions to
`--cache`. Every later analysis -- another detection limit, more bootstrap replicates,
stratification -- reuses that cache and needs no GPU and no checkpoint.

## Results

`results/canonical_3seed.csv` contains the three-seed aggregates used for the main comparison. `results/canonical_pairs.csv` contains seed-42 sequence-paired differences. `results/complexity_gflops.csv` records parameters, cumulative GFLOPs at 1280 pixels, and RTX 3090 throughput.

Per-image prediction caches are not stored in the Git history because of their size. They can be released as versioned repository assets; until that archive is attached, requests may be directed to the corresponding authors.

## License

This repository integrates with Ultralytics YOLO, whose open-source distribution uses AGPL-3.0. The code in this repository is therefore released under the GNU Affero General Public License v3.0; see `LICENSE`.

## Authors

Mengyao Chen, Baohua Guo, Jingyu Zhang, Haoyang Zhao, and David Bassir.
