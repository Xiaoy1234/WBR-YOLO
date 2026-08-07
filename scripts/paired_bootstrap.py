r"""Paired sequence-level bootstrap differences between two trained checkpoints.

For each pair (A, B) the script reports the AP50-95 difference and a 95% percentile
interval obtained by resampling the 61 test-dev sequences with replacement. Both
models are scored against the same ground truth and evaluated on the *same* resample
set, so the difference is strictly paired and the interval reflects sensitivity to
test-sequence composition.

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
    ("V17_fsca_noband_s42", "V02_p2_s42", "no-band over P2 (seed 42)"),
    ("V21_fsca_nop2_s42", "V01_baseline_s42", "WBR at P3 without P2 (seed 42)"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_common_args(ap)
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"),
                    help="evaluate a single pair instead of the manuscript set")
    args = ap.parse_args()

    pairs = ([(args.pair[0], args.pair[1], "ad-hoc pair")] if args.pair
             else list(DEFAULT_PAIRS))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = S.list_images(args.images)
    gt_dict, img_seq = S.build_gt(images)
    samples, nseq = S.bootstrap_samples(img_seq, args.nboot, args.boot_seed)
    print(f"=== VisDrone test-dev: {len(images)} images / {nseq} sequences ===")
    print(f"    evaluator=pycocotools  maxDets={args.max_dets}  N_boot={args.nboot}")

    # Evaluate each distinct run once; every pair reuses the same evalImgs.
    runs = sorted({r for p in pairs for r in p[:2]})
    evs, point_ap, boots = {}, {}, {}
    checked = False
    for run in runs:
        preds = S.load_or_predict(run, images, args.cache, args.runs, imgsz=args.imgsz)
        ev = S.make_eval(gt_dict, preds, max_dets=args.max_dets)
        st = S.full_stats(ev)
        if not checked:
            S.self_check(ev, img_seq, st[0])
            checked = True
        evs[run] = ev
        point_ap[run] = st[0]
        boots[run] = [S.map_on_positions(ev, pos) for pos in samples]
        print(f"  AP50-95={st[0]:.4f}")

    rows = []
    print()
    for a, b, desc in pairs:
        if a not in evs or b not in evs:
            print(f"  [skip] {a} - {b}: missing run")
            continue
        deltas = [x - y for x, y in zip(boots[a], boots[b]) if x == x and y == y]
        d = point_ap[a] - point_ap[b]
        lo, hi = S.percentile_ci(deltas)
        excludes_zero = not (lo <= 0 <= hi)
        rows.append({
            "pair": f"{a} - {b}", "description": desc, "max_dets": args.max_dets,
            "delta_AP50-95": f"{d:+.4f}", "ci95_lo": f"{lo:+.4f}", "ci95_hi": f"{hi:+.4f}",
            "interval_excludes_zero": "yes" if excludes_zero else "no",
            "n_seq": nseq, "n_boot": args.nboot,
        })
        verdict = "excludes zero" if excludes_zero else "includes zero"
        print(f"  {desc:38s} delta={d:+.4f}  95% CI=[{lo:+.4f},{hi:+.4f}]  {verdict}")

    if not rows:
        raise SystemExit("no pair could be evaluated")

    f = out_dir / "canonical_pairs.csv"
    with open(f, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[write] {f}")
    print("Note: intervals are conditional on the compared checkpoints and quantify "
          "test-sequence sampling, not between-seed variation.")


if __name__ == "__main__":
    main()
