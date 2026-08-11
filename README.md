# WBR-YOLO

Official reproducibility package for the manuscript **"Empirical Resolution Limits in High-Resolution UAV Small-Object Detection: Seed Variability, Evaluation Workflows, and a Stride-4 P2 Case Study"**.

WBR-YOLO evaluates a stride-4 P2 detection head and a lightweight wavelet band reconstruction (WBR) module on VisDrone2019-DET. The repository is intended to reproduce the controlled YOLO11m comparisons reported in the manuscript, including matched-seed training, ablations, paired sequence-level evaluation, and computational-cost reporting.

## Scope and interpretation

The main conclusion is deliberately bounded to the tested VisDrone2019-DET--YOLO11m--1280 design. The P2 effect changes direction across matched seeds and does not establish a stable AP50-95 advantage. WBR-YOLO shows descriptive three-seed mean AP50 and AP_S offsets, but its mean AP50-95 does not exceed the P2-free baseline; the available single-seed diagnostics do not identify a specific wavelet mechanism.

The source experiment directory used the internal identifier `FSCA` before the manuscript terminology was finalized. In the archived result files:

- `V01_baseline` = YOLO11m baseline
- `V02_p2` = YOLO11m-P2
- `V08_mca` = P2+EMA-CA
- `V12_fsca` = WBR-YOLO
- `V13_fsca_nofreq` = spatial replacement of the frequency path
- `V14_fsca_gate` = multiplicative-gating WBR ablation
- `V15_fsca_hionly` = high-frequency-only WBR ablation
- `V16_fsca_loonly` = low-frequency-only WBR ablation
- `V17_fsca_noband` = fixed-scaling WBR ablation
- `V18_yolov8m` = YOLOv8m reference
- `V19_yolov10m` = YOLOv10m reference
- `V21_fsca_nop2` = WBR placed at P3 without P2
- `V22_rtdetr` = RT-DETR-L reference

The identifiers are retained in `results/` to preserve provenance. The public code uses the manuscript term `WBR`.

## Repository contents

```text
WBR-YOLO/
├── configs/models/          # P2, EMA-CA, WBR, ablation, and WBR@P3 YAML files
├── results/                 # Derived tables and diagnostic summaries
├── scripts/
│   ├── train_visdrone.py    # Matched-seed training entry point
│   ├── seq_bootstrap.py     # Shared evaluation core (pycocotools + sequence bootstrap)
│   ├── eval_testdev.py      # Canonical test-dev metrics and three-seed aggregates
│   ├── paired_bootstrap.py  # Paired sequence-level bootstrap differences
│   ├── eval_strata.py       # Scene-stratified robustness analysis
│   ├── empirical_resolution.py  # Exact conditional three-seed MDE
│   ├── eval_frozen_predictions_dual_metrics.py  # Frozen-set code isolation
│   └── aggregate_seeds.py   # Training-log aggregation across matched seeds
├── wbr_yolo/
│   ├── attention.py         # EMA branch used by the V08 comparator
│   ├── legacy.py            # Non-shadowing aliases for archived checkpoints
│   ├── mca.py               # EMA-coordinate-attention fusion used by V08
│   ├── wbr.py               # WBR implementation
│   └── register.py          # Ultralytics 8.4.37 module registration
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

The VisDrone images and annotations are not redistributed. Obtain the dataset from the [official VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset) or allow Ultralytics to resolve `VisDrone.yaml`.

## Environment

The historical manuscript training runs used:

- Python 3.11
- PyTorch with CUDA
- Ultralytics 8.4.37
- NVIDIA RTX 3090, 24 GB
- input size 1280
- automatic mixed precision

The frozen-cache reanalysis and empirical-resolution scripts were verified separately
with Python 3.10.20, NumPy 2.2.6, pandas 2.3.3, Pillow 12.1.1, SciPy 1.15.3,
PyTorch 2.11.0+cu128, Ultralytics 8.4.37, and pycocotools 2.0.11. These are
distinct provenance records; the pinned analysis dependencies in `requirements.txt`
follow the environment used to verify the released analysis scripts, not the
historical training environment.

Install PyTorch for the CUDA version available on the target machine, then run:

```bash
pip install -r requirements.txt
```

## Model construction check

```bash
python -c "import wbr_yolo; from ultralytics import YOLO; YOLO('configs/models/yolo11m-p2-wbr.yaml')"
python -c "import wbr_yolo; from ultralytics import YOLO; YOLO('configs/models/yolo11m-p2-mca.yaml')"
python -c "import wbr_yolo; from ultralytics import YOLO; YOLO('configs/models/yolo11m-p3-wbr.yaml')"
```

## Archived checkpoint compatibility

Archived full-model checkpoints retain the source-tree pickle names `nmv_ext`,
`nmv.modules.mca`, and `nmv.modules.attention`. Import `wbr_yolo` before passing
one of those checkpoints to PyTorch or Ultralytics; the import installs compatible
aliases only when the original modules are not available and maps the historical
`FSCA.c` attribute to the public `WBR.channels` representation:

```python
import wbr_yolo  # must precede checkpoint deserialization
from ultralytics import YOLO

model = YOLO("/path/to/archived/best.pt")
```

These aliases exist solely for checkpoint deserialization. New models and YAML files
should use the public `WBR` name.

## Matched-seed training

Run one configuration and seed:

```bash
python scripts/train_visdrone.py --model baseline --seed 42
python scripts/train_visdrone.py --model p2 --seed 42
python scripts/train_visdrone.py --model mca --seed 42
python scripts/train_visdrone.py --model wbr --seed 42
python scripts/train_visdrone.py --model wbr-p3 --seed 42
```

Use seeds `1`, `2`, and `42` for the matched-seed comparison. Training directories use the immutable archived identifiers expected by the evaluation scripts: the commands above write `V01_baseline_s42`, `V02_p2_s42`, `V08_mca_s42`, `V12_fsca_s42`, and `V21_fsca_nop2_s42`. The source run records identify `yolo11m-p2-mca.yaml` as the V08 EMA-CA configuration and `yolo11m-p3-fsca.yaml` as the V21 P3 pilot; the latter is published here with the finalized module name as `yolo11m-p3-wbr.yaml`. The archived V21 result is seed 42 only. The same entry point exposes the public WBR ablations as `wbr-no-freq`, `wbr-gate`, `wbr-hi-only`, `wbr-lo-only`, and `wbr-no-band`. The script fixes the main manuscript protocol: 150 epochs, patience 50, batch size 2, image size 1280, SGD, cosine learning-rate schedule, deterministic training, disk caching, and no multi-scale training or test-time augmentation.

## Evaluation

The canonical matched-architecture test-dev tables are produced by the scripts below
within one pycocotools workflow. `seq_bootstrap.py` holds the shared scoring and
resampling code; the other three import it, so there is one implementation of the
mathematics.

```bash
# Point estimates, per-class AP, and three-seed mean +- sample SD
python scripts/eval_testdev.py --images /data/VisDrone/images/test --runs runs

# Nine core paired sequence-level comparisons, three metrics, 1,000 resamples
python scripts/paired_bootstrap.py --images /data/VisDrone/images/test --runs runs \
    --core-only --nboot 1000 --max-dets 100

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

**COCOeval detection-count convention.** With `useCats=1`, COCOeval applies
`maxDets` per image and category. This is not the same quantity as Ultralytics
`max_det`, which is a class-agnostic total per image before metric matching. The
manuscript's main pycocotools tables use COCOeval maxDets=100. Raising it to 300
relaxes the per-image-category COCOeval cap; it does not retrospectively change the
class-agnostic per-image cap used when the cached predictions were generated:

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

**Empirical resolution of the three-seed comparison.** For AP50-95 at maxDets=100,
the full-precision matched V02-minus-V01 effects are +0.18, +0.36, and -1.37
percentage points for seeds 1, 2, and 42. Their sample standard deviation is
0.950 pp and the Student-t 95% confidence half-width for the mean is 2.360 pp
(about 2.4 pp). The exact two-sided noncentral-t calculation in
`scripts/empirical_resolution.py` gives an 80%-power conditional MDE of 3.101 pp
(about 3.1 pp). An earlier normal-approximation value of 3.4 pp is superseded by
the exact 3.1 pp result. This is a resolution
statement conditional on this design and observed three-seed dispersion, not a
universal performance floor.

```bash
python scripts/empirical_resolution.py \
    --csv results/core_3seed_testdev_maxdets100.csv \
    --treatment V02_p2 --control V01_baseline --metric AP50-95
```

**Complexity and forward-only FPS.** `scripts/benchmark_complexity.py` reproduces
the archived protocol: a batch-one zero tensor at 1280 x 1280, FP16 CUDA, eight
warm-up forwards, and 40 timed forwards with CUDA synchronization immediately
before and after timing. GFLOPs come from Ultralytics `model.info` (thop-backed).
The reported FPS is model-forward throughput only: it excludes image I/O,
preprocessing, decoding, NMS, and metrics, and it remains hardware/software
specific rather than an end-to-end deployment latency. Recomputed values default
to `complexity_gflops_recomputed.csv` for explicit comparison with, rather than
replacement of, the archived `complexity_gflops.csv` table.

```bash
python scripts/benchmark_complexity.py --runs runs --imgsz 1280 \
    --warmup 8 --iterations 40 --device cuda:0 \
    --out results/complexity_gflops_recomputed.csv
```

**Caching.** The first evaluation of a run writes its per-image predictions to
`--cache`. Later analyses up to the cache's declared detector `max_det` -- including
more bootstrap replicates and stratification -- need no GPU or checkpoint. A higher
limit requires a newly generated cache rather than rescoring truncated predictions. The experiment
archive contains complete caches for V08 seeds 1, 2, and 42; the large JSON files are
excluded from Git history and are intended for release as versioned assets.

**Workflow boundary.** The manuscript also reports a 2.08 percentage-point difference
between a pycocotools workflow and an Ultralytics workflow applied to the same
checkpoint and test split. The workflows generated separate predictions, so that
quantity is not attributed to evaluator code. A code-only comparison requires one
frozen prediction set to be converted into both metric implementations. The repository
now provides `scripts/eval_frozen_predictions_dual_metrics.py`, which records cache
hashes and feeds cached COCO-format detections to pycocotools and Ultralytics
`DetMetrics` without inference. For code-only isolation, a common class-agnostic
top-300 prefilter is applied once and the resulting identical detection set is passed
to both implementations; COCOeval maxDets=300 is then only a non-binding
per-image-category upper bound:

```bash
python scripts/eval_frozen_predictions_dual_metrics.py \
    --images /data/VisDrone/images/test --cache /data/preds_cache \
    --run V01_baseline_s42 --max-dets 300
```

The 12-run table is in `results/frozen_dual_metrics/`. Its reused Ultralytics
endpoints are isolated in a sanitized reuse-only source file; independently rerun
baseline-s42 end-to-end outputs in `baseline_s42_end_to_end/` reproduce the
corresponding row exactly.

## Results

`results/core_3seed_testdev_maxdets100.csv` is the authoritative full-precision
per-run table for the four core configurations and matched seeds 1, 2, and 42.
`results/canonical_3seed.csv` contains their exact mean/sample-SD aggregates plus
clearly identified supplementary single-seed rows; SD fields are blank for those
`n_seed=1` rows because a sample SD is undefined. `results/canonical_testdev.csv`
is a legacy detailed seed-42 subset retained for per-class and size-stratified
fields; it is not the authoritative core coverage table.

`results/core_paired_bootstrap_multimetric_n1000.csv` contains the nine core
sequence-paired comparisons for AP50-95, AP50, and AP_S with 1,000-resample 95%
percentile intervals; its audit JSON records seed, resample count, maxDets, and
script hashes. `results/canonical_pairs.csv` is the older seed-42 subset.
`results/empirical_resolution.json` records the exact three-seed resolution
calculation and in-repository source hash. `results/frozen_dual_metrics/` contains
the valid shared-cap maxDets=300 code-isolation table and independent baseline
end-to-end check. `results/complexity_gflops.csv` records parameters, GFLOPs, and
RTX 3090 forward-only throughput under the protocol above. Diagnostic provenance
and interpretation limits are documented in `results/diagnostics/README.md`.

Per-image prediction caches are not stored in the Git history because of their size. They can be released as versioned repository assets; until that archive is attached, requests may be directed to the corresponding authors.

## License

This repository integrates with Ultralytics YOLO, whose open-source distribution uses AGPL-3.0. The code in this repository is therefore released under the GNU Affero General Public License v3.0; see `LICENSE`.

## Authors

Mengyao Chen, Baohua Guo, Jingyu Zhang, Haoyang Zhao, and David Bassir.
