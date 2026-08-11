r"""Paired sequence-level bootstrap differences between two trained checkpoints.

For each pair (A, B) the script reports AP50-95, AP50, and AP_S differences with 95%
percentile intervals obtained by resampling the 61 test-dev sequences with
replacement. Both models are scored against the same ground truth and evaluated on
the *same* resample set, so every difference is strictly paired.
All three metrics use one pycocotools evaluator and one COCOeval ``maxDets``
setting; with ``useCats=1``, that cap is per image and category.

What the interval does and does not mean
----------------------------------------
Each interval is conditional on the two fixed checkpoints being compared. It measures
sensitivity to which sequences happen to be in the test set. It is NOT a confidence
interval across training seeds -- that quantity is the between-run sample standard
deviation reported by ``eval_testdev.py``. The manuscript reports both separately
because they answer different questions.

Examples
--------
Manuscript convention::

    python scripts/paired_bootstrap.py --images /data/VisDrone/images/test --runs runs

A single ad-hoc pair::

    python scripts/paired_bootstrap.py --images /data/VisDrone/images/test \
        --pair V12_fsca_s42 V01_baseline_s42
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import statistics
from pathlib import Path

import seq_bootstrap as S

# (A, B, description) -- reported as delta = A - B, matching the manuscript's direction.
DEFAULT_PAIRS = [
    ("V02_p2_s1", "V01_baseline_s1", "P2 effect (seed 1)"),
    ("V02_p2_s2", "V01_baseline_s2", "P2 effect (seed 2)"),
    ("V02_p2_s42", "V01_baseline_s42", "P2 effect (seed 42)"),
    ("V12_fsca_s1", "V02_p2_s1", "WBR over P2 (seed 1)"),
    ("V12_fsca_s2", "V02_p2_s2", "WBR over P2 (seed 2)"),
    ("V12_fsca_s42", "V02_p2_s42", "WBR over P2 (seed 42)"),
    ("V12_fsca_s42", "V01_baseline_s42", "WBR-YOLO over baseline (seed 42)"),
    ("V08_mca_s1", "V02_p2_s1", "EMA-CA over P2 (seed 1)"),
    ("V08_mca_s2", "V02_p2_s2", "EMA-CA over P2 (seed 2)"),
    ("V08_mca_s42", "V02_p2_s42", "EMA-CA over P2 (seed 42)"),
    ("V08_mca_s1", "V01_baseline_s1", "EMA-CA over baseline (seed 1)"),
    ("V08_mca_s2", "V01_baseline_s2", "EMA-CA over baseline (seed 2)"),
    ("V08_mca_s42", "V01_baseline_s42", "EMA-CA over baseline (seed 42)"),
    ("V17_fsca_noband_s42", "V02_p2_s42", "no-band over P2 (seed 42)"),
    ("V21_fsca_nop2_s42", "V01_baseline_s42", "WBR at P3 without P2 (seed 42)"),
]
CORE_PAIRS = [
    pair for pair in DEFAULT_PAIRS
    if pair[2].startswith(("P2 effect", "WBR over P2", "EMA-CA over P2"))
]

CORE_CONFIGS = [
    ("V01_baseline", "YOLO11m"),
    ("V02_p2", "YOLO11m-P2"),
    ("V08_mca", "P2+EMA-CA"),
    ("V12_fsca", "WBR-YOLO"),
]
CORE_SEEDS = (1, 2, 42)
FAST_RESAMPLE_TOL = 1e-6
DEFAULT_FAST_CHECK_SAMPLES = 5


def validate_fast_resamples(
    ev, prepared, sequence_counts, samples, boot_seed, n_checks, batch_size
):
    """Compare randomly selected weighted and explicitly expanded resamples."""
    if n_checks <= 0:
        return None
    requested_checks = n_checks
    n_checks = min(n_checks, len(samples))
    rng = random.Random(boot_seed ^ 0x5EEDC0DE)
    indices = sorted(rng.sample(range(len(samples)), n_checks))
    selected_counts = [sequence_counts[index] for index in indices]
    fast = S.bootstrap_metrics_from_sequence_counts(
        prepared, selected_counts, batch_size=min(batch_size, n_checks)
    )
    max_by_metric = {metric: 0.0 for metric in S.BOOTSTRAP_METRICS}
    details = []
    for local_index, bootstrap_index in enumerate(indices):
        slow = S.metrics_on_positions(ev, samples[bootstrap_index])
        diffs = {}
        for metric in S.BOOTSTRAP_METRICS:
            diff = abs(fast[metric][local_index] - slow[metric])
            diffs[metric] = diff
            max_by_metric[metric] = max(max_by_metric[metric], diff)
            if diff > FAST_RESAMPLE_TOL:
                raise SystemExit(
                    "fast sequence accumulator resample check failed: "
                    f"bootstrap={bootstrap_index} metric={metric} diff={diff:.3e}"
                )
        details.append({"bootstrap_index": bootstrap_index, "absolute_diff": diffs})
    overall = max(max_by_metric.values(), default=0.0)
    print(
        f"  [fast-resample/ok] random_checks={n_checks} "
        f"indices={indices} max_abs_diff={overall:.3e}"
    )
    for metric in S.BOOTSTRAP_METRICS:
        print(f"    {metric}: max_abs_diff={max_by_metric[metric]:.3e}")
    return {
        "n_random_resamples_checked": n_checks,
        "n_random_resamples_requested": requested_checks,
        "bootstrap_indices_zero_based": indices,
        "selection_seed": boot_seed ^ 0x5EEDC0DE,
        "tolerance": FAST_RESAMPLE_TOL,
        "max_absolute_diff": overall,
        "max_absolute_diff_by_metric": max_by_metric,
        "checks": details,
    }


def write_core_summaries(out_dir, points, max_dets):
    """Write four-configuration seed-wise points and complete three-seed summaries."""
    point_rows, summary_rows = [], []
    for base, label in CORE_CONFIGS:
        got = []
        for seed in CORE_SEEDS:
            run = f"{base}_s{seed}"
            if run not in points:
                continue
            values = points[run]
            got.append((seed, values))
            point_rows.append({
                "run": run, "config": base, "label": label, "seed": seed,
                "max_dets": max_dets,
                "AP50": f"{values['AP50']:.17g}",
                "AP50-95": f"{values['AP50-95']:.17g}",
                "AP_small": f"{values['AP_S']:.17g}",
            })
        if len(got) != len(CORE_SEEDS):
            continue

        def mean_sd(metric):
            vals = [values[metric] for _, values in got]
            return statistics.mean(vals), statistics.stdev(vals)

        ap50_mean, ap50_sd = mean_sd("AP50")
        ap_mean, ap_sd = mean_sd("AP50-95")
        aps_mean, aps_sd = mean_sd("AP_S")
        summary_rows.append({
            "config": base, "label": label, "max_dets": max_dets,
            "n_seed": len(got), "seeds": ",".join(str(seed) for seed, _ in got),
            "AP50_mean": f"{ap50_mean:.17g}", "AP50_sd": f"{ap50_sd:.17g}",
            "AP50-95_mean": f"{ap_mean:.17g}", "AP50-95_sd": f"{ap_sd:.17g}",
            "AP_small_mean": f"{aps_mean:.17g}", "AP_small_sd": f"{aps_sd:.17g}",
        })

    written = []
    if point_rows:
        path = out_dir / "canonical_points_multimetric.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(point_rows[0]))
            writer.writeheader()
            writer.writerows(point_rows)
        written.append(path)
    if summary_rows:
        path = out_dir / "canonical_3seed_multimetric.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
        written.append(path)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_common_args(ap)
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"),
                    help="evaluate a single pair instead of the manuscript set")
    ap.add_argument("--core-only", action="store_true",
                    help="run the nine P2-baseline, WBR-P2, and EMA-CA-P2 seed pairs")
    ap.add_argument("--bootstrap-batch", type=int, default=16,
                    help="number of sequence-count replicates evaluated together")
    ap.add_argument("--fast-check-samples", type=int,
                    default=DEFAULT_FAST_CHECK_SAMPLES,
                    help="number of random resamples checked against the expanded slow path")
    ap.add_argument("--fast-check-only", action="store_true",
                    help="run only the fast/slow validation on the first selected run")
    args = ap.parse_args()

    if args.pair:
        pairs = [(args.pair[0], args.pair[1], "ad-hoc pair")]
    else:
        pairs = list(CORE_PAIRS if args.core_only else DEFAULT_PAIRS)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = S.list_images(args.images)
    strict_split = not args.allow_nonstandard_split
    gt_dict, img_seq = S.build_gt(images, strict_labels=strict_split)
    S.validate_visdrone_testdev(images, img_seq, strict=strict_split)
    samples, nseq = S.bootstrap_samples(img_seq, args.nboot, args.boot_seed)
    sequence_keys = tuple(sorted(set(img_seq.values())))
    sequence_counts = S.sequence_counts_from_samples(samples, img_seq, sequence_keys)
    print(f"=== VisDrone test-dev: {len(images)} images / {nseq} sequences ===")
    print(f"    evaluator=pycocotools  maxDets={args.max_dets}  N_boot={args.nboot}")

    # Evaluate each distinct run once; every pair reuses the same bootstrap draws.
    runs = sorted({r for p in pairs for r in p[:2]})
    available, points, boots = set(), {}, {}
    checked = False
    fast_path_audit = None
    for run in runs:
        preds = S.load_or_predict(
            run, images, args.cache, args.runs, imgsz=args.imgsz,
            max_det=args.prediction_max_det, scoring_max_dets=args.max_dets,
        )
        ev = S.make_eval(gt_dict, preds, max_dets=args.max_dets)
        st = S.full_stats(ev)
        run_checks = not checked
        if run_checks:
            ok, _ = S.self_check_metrics(ev, img_seq, st)
            if not ok:
                raise SystemExit("multi-metric accumulate self-check failed; bootstrap aborted")
        available.add(run)
        points[run] = {m: float(st[S.METRIC_STAT_INDEX[m]]) for m in S.BOOTSTRAP_METRICS}
        prepared = S.prepare_sequence_accumulator(ev, img_seq)
        if prepared["sequence_keys"] != sequence_keys:
            raise SystemExit("prepared sequence order differs from bootstrap count order")
        if run_checks:
            fast_full = S.bootstrap_metrics_from_sequence_counts(
                prepared, [[1] * len(sequence_keys)], batch_size=1
            )
            for metric in S.BOOTSTRAP_METRICS:
                expected = points[run][metric]
                diff = abs(fast_full[metric][0] - expected)
                level = "ok" if diff <= 1e-10 else "FAIL"
                print(f"  [fast-full/{level}] {metric}: diff={diff:.2e}")
                if diff > 1e-10:
                    raise SystemExit("fast sequence accumulator full-set check failed")

        progress_state = {"bucket": 0}

        def show_progress(done, total):
            bucket = min(10, (done * 10) // total)
            if bucket > progress_state["bucket"] or done == total:
                progress_state["bucket"] = bucket
                print(f"    bootstrap {done}/{total}", flush=True)

        if run_checks:
            fast_path_audit = validate_fast_resamples(
                ev, prepared, sequence_counts, samples, args.boot_seed,
                args.fast_check_samples, args.bootstrap_batch,
            )
            checked = True
            if args.fast_check_only:
                if fast_path_audit is None:
                    raise SystemExit("--fast-check-only requires --fast-check-samples > 0")
                fast_path_audit.update({
                    "validation_run": run,
                    "metrics": list(S.BOOTSTRAP_METRICS),
                    "max_dets": args.max_dets,
                    "n_boot_population": args.nboot,
                    "bootstrap_seed": args.boot_seed,
                    "method": (
                        "weighted sequence multiplicities versus expanded image positions"
                    ),
                })
                audit_path = out_dir / "fast_path_validation.json"
                audit_path.write_text(
                    json.dumps(fast_path_audit, indent=2), encoding="utf-8"
                )
                print(f"[write] {audit_path}")
                return
        boots[run] = S.bootstrap_metrics_from_sequence_counts(
            prepared, sequence_counts, batch_size=args.bootstrap_batch,
            progress=show_progress,
        )
        print("  " + "  ".join(f"{m}={points[run][m]:.4f}"
                               for m in S.BOOTSTRAP_METRICS))
        del prepared, ev, preds
        gc.collect()

    rows = []
    print()
    for a, b, desc in pairs:
        if a not in available or b not in available:
            print(f"  [skip] {a} - {b}: missing run")
            continue
        summaries = {}
        for metric in S.BOOTSTRAP_METRICS:
            deltas = [x - y for x, y in zip(boots[a][metric], boots[b][metric])
                      if x == x and y == y]
            delta = points[a][metric] - points[b][metric]
            lo, hi = S.percentile_ci(deltas)
            summaries[metric] = (delta, lo, hi, not (lo <= 0 <= hi))
        d, lo, hi, excludes_zero = summaries["AP50-95"]
        rows.append({
            "pair": f"{a} - {b}", "description": desc, "max_dets": args.max_dets,
            "delta_AP50-95": f"{d:+.4f}", "ci95_lo": f"{lo:+.4f}", "ci95_hi": f"{hi:+.4f}",
            "interval_excludes_zero": "yes" if excludes_zero else "no",
            "delta_AP50": f"{summaries['AP50'][0]:+.4f}",
            "AP50_ci95_lo": f"{summaries['AP50'][1]:+.4f}",
            "AP50_ci95_hi": f"{summaries['AP50'][2]:+.4f}",
            "AP50_interval_excludes_zero": "yes" if summaries["AP50"][3] else "no",
            "delta_AP_S": f"{summaries['AP_S'][0]:+.4f}",
            "AP_S_ci95_lo": f"{summaries['AP_S'][1]:+.4f}",
            "AP_S_ci95_hi": f"{summaries['AP_S'][2]:+.4f}",
            "AP_S_interval_excludes_zero": "yes" if summaries["AP_S"][3] else "no",
            "n_seq": nseq, "n_boot": args.nboot,
        })
        print(f"  {desc}")
        for metric in S.BOOTSTRAP_METRICS:
            md, mlo, mhi, mexcl = summaries[metric]
            verdict = "excludes zero" if mexcl else "includes zero"
            print(f"    {metric:7s} delta={md:+.4f}  "
                  f"95% CI=[{mlo:+.4f},{mhi:+.4f}]  {verdict}")

    if not rows:
        raise SystemExit("no pair could be evaluated")

    f = out_dir / "canonical_pairs.csv"
    with open(f, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[write] {f}")
    for summary_path in write_core_summaries(out_dir, points, args.max_dets):
        print(f"[write] {summary_path}")
    if fast_path_audit is not None:
        fast_path_audit.update({
            "validation_run": runs[0],
            "metrics": list(S.BOOTSTRAP_METRICS),
            "max_dets": args.max_dets,
            "n_boot_population": args.nboot,
            "bootstrap_seed": args.boot_seed,
            "method": "weighted sequence multiplicities versus expanded image positions",
        })
        audit_path = out_dir / "fast_path_validation.json"
        audit_path.write_text(json.dumps(fast_path_audit, indent=2), encoding="utf-8")
        print(f"[write] {audit_path}")
    print("Note: intervals are conditional on the compared checkpoints and quantify "
          "test-sequence sampling, not between-seed variation.")


if __name__ == "__main__":
    main()
