r"""Canonical VisDrone test-dev evaluation under a single pycocotools convention.

Produces the point estimates behind the manuscript's main tables:

  * ``canonical_testdev.csv``  per-run AP50 / AP50-95 / AP_S / AP_M / AP_L,
                               per-class AP and AP_small, and a single-model
                               sequence-level bootstrap interval
  * ``canonical_3seed.csv``    per-configuration mean and sample standard deviation
                               across matched seeds

Every number comes from one pycocotools workflow at one detection limit, so values in
these two files may be compared with each other. They may NOT be compared directly
with the archived Ultralytics workflow output: the two workflows generated separate
predictions and differ by roughly 0.02 AP50-95 on the same seed-42 baseline checkpoint.
That complete-workflow difference does not isolate evaluator-code effects.

Examples
--------
Reproduce the manuscript convention (maxDets = 100)::

    python scripts/eval_testdev.py --images /data/VisDrone/images/test --runs runs

Sensitivity analysis for dense scenes, reusing the same caches (no GPU needed)::

    python scripts/eval_testdev.py --images /data/VisDrone/images/test \
        --max-dets 300 --out results_maxdets300
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import seq_bootstrap as S

# Configurations trained with all three matched seeds.
CORE_3SEED = ["V01_baseline", "V02_p2", "V08_mca", "V12_fsca"]
SEEDS = [42, 1, 2]

# Single-seed (seed 42) ablations and reference detectors.
SINGLE = ["V13_fsca_nofreq", "V14_fsca_gate", "V15_fsca_hionly", "V16_fsca_loonly",
          "V17_fsca_noband", "V18_yolov8m", "V19_yolov10m", "V21_fsca_nop2", "V22_rtdetr"]

# Internal run identifiers predate the manuscript terminology; see results/README.md.
RUN_LABELS = {
    "V01_baseline": "YOLO11m",
    "V02_p2": "YOLO11m-P2",
    "V08_mca": "P2+EMA-CA",
    "V12_fsca": "WBR-YOLO",
    "V13_fsca_nofreq": "spatial replaces frequency path",
    "V14_fsca_gate": "multiplicative gating",
    "V15_fsca_hionly": "high-frequency input only",
    "V16_fsca_loonly": "low-frequency input only",
    "V17_fsca_noband": "fixed band scaling (no-band)",
    "V18_yolov8m": "YOLOv8m",
    "V19_yolov10m": "YOLOv10m",
    "V21_fsca_nop2": "WBR at P3 without P2",
    "V22_rtdetr": "RT-DETR-L",
}


def candidate_runs(only=None):
    names = [f"{b}_s{s}" for b in CORE_3SEED for s in SEEDS]
    names += [f"{b}_s42" for b in SINGLE]
    return [n for n in names if not only or n == only]


def available(runs, cache_dir, runs_dir):
    """Keep runs that have either a prediction cache or a checkpoint."""
    out = []
    for n in runs:
        has_cache = (Path(cache_dir) / f"{n}_testdev.json").exists()
        has_weights = (Path(runs_dir) / n / "weights" / "best.pt").exists()
        if has_cache or has_weights:
            out.append(n)
        else:
            print(f"  [skip] {n}: no prediction cache and no best.pt")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_common_args(ap)
    ap.add_argument("--only", help="evaluate a single run and exit")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = S.list_images(args.images)
    strict_split = not args.allow_nonstandard_split
    gt_dict, img_seq = S.build_gt(images, strict_labels=strict_split)
    S.validate_visdrone_testdev(images, img_seq, strict=strict_split)
    samples, nseq = S.bootstrap_samples(img_seq, args.nboot, args.boot_seed)
    print(f"=== VisDrone test-dev: {len(images)} images / {nseq} sequences ===")
    print(f"    evaluator=pycocotools  maxDets={args.max_dets}  "
          f"N_boot={args.nboot}  boot_seed={args.boot_seed}")

    runs = available(candidate_runs(args.only), args.cache, args.runs)
    if not runs:
        raise SystemExit("no evaluable runs found")

    points = {}
    checked = False
    for run in runs:
        preds = S.load_or_predict(
            run, images, args.cache, args.runs, imgsz=args.imgsz,
            max_det=args.prediction_max_det, scoring_max_dets=args.max_dets,
        )
        ev = S.make_eval(gt_dict, preds, max_dets=args.max_dets)
        st = S.full_stats(ev)
        if not checked:                     # verify the custom accumulate once
            S.self_check(ev, img_seq, st[0])
            checked = True
        boot = [S.map_on_positions(ev, pos) for pos in samples]
        lo, hi = S.percentile_ci(boot)
        points[run] = dict(map50=st[1], map=st[0], ap_s=st[3], ap_m=st[4], ap_l=st[5],
                           ci_lo=lo, ci_hi=hi, per_class=S.per_class_ap(ev))
        print(f"  AP50-95={st[0]:.4f}  AP50={st[1]:.4f}  AP_S={st[3]:.4f}  "
              f"AP_M={st[4]:.4f}  AP_L={st[5]:.4f}  95% CI=[{lo:.4f},{hi:.4f}]")

    classes = list(S.VISDRONE_NAMES)
    f1 = out_dir / "canonical_testdev.csv"
    with open(f1, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["run", "label", "max_dets", "AP50", "AP50-95", "AP_small",
                    "AP_medium", "AP_large", "ci95_lo", "ci95_hi"]
                   + [f"AP[{c}]" for c in classes] + [f"AP_small[{c}]" for c in classes])
        for run in runs:
            p = points[run]
            base = run.rsplit("_s", 1)[0]
            w.writerow([run, RUN_LABELS.get(base, base), args.max_dets,
                        f"{p['map50']:.4f}", f"{p['map']:.4f}", f"{p['ap_s']:.4f}",
                        f"{p['ap_m']:.4f}", f"{p['ap_l']:.4f}",
                        f"{p['ci_lo']:.4f}", f"{p['ci_hi']:.4f}"]
                       + [f"{p['per_class'][c]['AP']:.4f}" for c in classes]
                       + [f"{p['per_class'][c]['AP_small']:.4f}" for c in classes])
    print(f"\n[write] {f1}")

    f2 = out_dir / "canonical_3seed.csv"
    with open(f2, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["config", "label", "max_dets", "n_seed", "seeds",
                    "AP50_mean", "AP50_sd", "AP50-95_mean", "AP50-95_sd",
                    "AP_small_mean", "AP_small_sd"])
        for b in CORE_3SEED + SINGLE:
            seeds = SEEDS if b in CORE_3SEED else [42]
            got = [(s, points[f"{b}_s{s}"]) for s in seeds if f"{b}_s{s}" in points]
            if not got:
                continue

            def ms(key, _got=got):
                vals = [g[key] for _, g in _got]
                # Sample standard deviation (n-1), matching the manuscript.
                return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)

            def fmt(value):
                return "" if value is None else f"{value:.4f}"

            m50, s50 = ms("map50")
            m, s = ms("map")
            msm, ssm = ms("ap_s")
            w.writerow([b, RUN_LABELS.get(b, b), args.max_dets, len(got),
                        ",".join(str(sd) for sd, _ in got),
                        f"{m50:.4f}", fmt(s50), f"{m:.4f}", fmt(s),
                        f"{msm:.4f}", fmt(ssm)])
    print(f"[write] {f2}")


if __name__ == "__main__":
    main()
