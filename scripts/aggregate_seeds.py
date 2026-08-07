r"""Aggregate matched-seed training runs from Ultralytics ``results.csv`` files.

Reads ``<runs>/<config>_s<seed>/results.csv``, selects each run's best epoch, and
reports the mean and sample standard deviation across seeds for every configuration.
Also reports seed-paired differences with a paired t statistic.

Scope
-----
These are *validation-split* training metrics recorded by Ultralytics during training.
They are useful for checking run health -- how many epochs each run actually trained,
where its best epoch fell, whether one seed diverged -- and for the between-run
dispersion statistics. They are NOT the manuscript's reported test-dev numbers, which
come from ``eval_testdev.py`` under the pycocotools convention. Do not mix the two.

The paired t statistic tests only training randomness at fixed test data. It does not
account for test-sequence sampling; that is what the sequence bootstrap in
``paired_bootstrap.py`` measures. The manuscript reports both separately.

Depends only on the standard library (plus SciPy if available for exact p values), so
it runs in any interpreter without torch or ultralytics.

Example
-------
    python scripts/aggregate_seeds.py --runs runs
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path

MAP50 = "metrics/mAP50(B)"
MAP5095 = "metrics/mAP50-95(B)"


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _get(row, key):
    k = next((c for c in row if c == key or c.replace(" ", "") == key), None)
    return _f(row[k]) if k else None


def best_row(csv_path):
    """Return the best epoch's metrics for one run.

    Ultralytics 8.4.37 defines fitness as plain mAP50-95 (weights [0, 0, 0, 1]), so the
    best epoch is the one maximising that column -- matching how ``best.pt`` is chosen.
    """
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(fh)]
    rows = [r for r in rows if r]
    if not rows:
        return None
    br = max(rows, key=lambda r: _get(r, MAP5095) or 0.0)
    epoch = _get(br, "epoch")
    return dict(
        epochs=len(rows),
        best_epoch=int(epoch) if epoch is not None else None,
        mAP50=_get(br, MAP50),
        mAP5095=_get(br, MAP5095),
        precision=_get(br, "metrics/precision(B)"),
        recall=_get(br, "metrics/recall(B)"),
    )


def base_of(run_name):
    return re.sub(r"_s\d+$", "", run_name)


def is_complete(results_csv):
    """A finished run writes ``results.png`` next to ``results.csv``."""
    return (Path(results_csv).parent / "results.png").exists()


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.4f} (n=1)"
    # Sample standard deviation (n-1), matching the manuscript.
    return f"{statistics.mean(vals):.4f}+-{statistics.stdev(vals):.4f}"


def paired_t(deltas):
    d = [x for _, x in deltas]
    n = len(d)
    if n < 2:
        return None
    mean = statistics.mean(d)
    sd = statistics.stdev(d)
    if sd == 0:
        return mean, float("inf"), n
    return mean, mean / (sd / math.sqrt(n)), n


def p_value(t, n):
    """Exact two-sided p when SciPy is present, otherwise a critical-value read-out."""
    try:
        from scipy import stats
        return f"p={2 * (1 - stats.t.cdf(abs(t), df=n - 1)):.4f}"
    except Exception:
        # Critical values are indexed by df = n - 1.
        crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447}.get(n, 2.0)
        verdict = "significant at .05" if abs(t) > crit else "not significant at .05"
        return f"|t|={abs(t):.2f} vs t.05(df={n - 1})~{crit} -> {verdict}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs", help="directory holding <run>/results.csv")
    ap.add_argument("--expect-seeds", type=int,
                    help="fail if any configuration has fewer completed seeds than this")
    ap.add_argument("--csv", help="optional path to write the per-run table")
    args = ap.parse_args()

    all_files = sorted(glob.glob(str(Path(args.runs) / "*" / "results.csv")))
    if not all_files:
        raise SystemExit(f"no results.csv found under {args.runs}")
    files = [f for f in all_files if is_complete(f)]
    skipped = [os.path.basename(os.path.dirname(f)) for f in all_files if not is_complete(f)]
    if skipped:
        print(f"[skip] unfinished runs (no results.png): {', '.join(sorted(skipped))}")
    if not files:
        raise SystemExit(f"no completed run under {args.runs}")

    per_seed = defaultdict(dict)
    for f in files:
        run = os.path.basename(os.path.dirname(f))
        m = best_row(f)
        if not m:
            continue
        hit = re.search(r"_s(\d+)$", run)
        per_seed[base_of(run)][int(hit.group(1)) if hit else 0] = m

    print("=" * 96)
    print(f"Matched-seed aggregation over {args.runs}  (validation-split training metrics)")
    print("=" * 96)
    print(f"{'config':22s}{'seeds':12s}{'epochs':>18s}{'mAP50':>18s}{'mAP50-95':>18s}")
    print("-" * 96)
    incomplete = []
    for base in sorted(per_seed):
        sd = per_seed[base]
        flag = ""
        if args.expect_seeds and len(sd) < args.expect_seeds:
            flag = f"  <- {len(sd)}/{args.expect_seeds} seeds"
            incomplete.append((base, len(sd)))
        epochs = "/".join(str(sd[s]["epochs"]) for s in sorted(sd))
        print(f"{base:22s}{','.join(str(s) for s in sorted(sd)):12s}"
              f"{epochs:>18s}"
              f"{fmt([sd[s]['mAP50'] for s in sd]):>18s}"
              f"{fmt([sd[s]['mAP5095'] for s in sd]):>18s}{flag}")

    print("\nPer-run detail (epochs / best epoch)")
    print("-" * 96)
    rows = []
    for base in sorted(per_seed):
        for s in sorted(per_seed[base]):
            m = per_seed[base][s]
            rows.append(dict(config=base, seed=s, total_epochs=m["epochs"],
                             best_epoch=m["best_epoch"],
                             best_val_mAP50=m["mAP50"], best_val_mAP5095=m["mAP5095"]))
            print(f"  {base}_s{s:<4d} epochs={m['epochs']:>4}  best_epoch={m['best_epoch']:>4}"
                  f"  best_val_mAP50-95={m['mAP5095']:.4f}")

    print("\nSeed-paired differences (delta = mAP50-95 of A minus B, matched seeds)")
    print("-" * 96)
    def find(pred):
        return next((b for b in per_seed if pred(b.lower())), None)

    wbr = find(lambda b: b.endswith("_fsca") or b.endswith("_wbr"))
    p2 = find(lambda b: b.endswith("_p2"))
    baseline = find(lambda b: "baseline" in b)
    any_pair = False
    for a, b in [(p2, baseline), (wbr, p2), (wbr, baseline)]:
        if not a or not b or a == b:
            continue
        seeds = sorted(set(per_seed[a]) & set(per_seed[b]))
        deltas = [(s, per_seed[a][s]["mAP5095"] - per_seed[b][s]["mAP5095"])
                  for s in seeds
                  if per_seed[a][s]["mAP5095"] is not None
                  and per_seed[b][s]["mAP5095"] is not None]
        if not deltas:
            continue
        any_pair = True
        detail = ", ".join(f"s{s}:{d:+.4f}" for s, d in deltas)
        line = f"  {a} vs {b}: mean={statistics.mean([d for _, d in deltas]):+.4f}  [{detail}]"
        res = paired_t(deltas)
        if res:
            _, t, n = res
            line += f"  | paired t={t:+.2f}, n={n}, {p_value(t, n)}"
        print(line)
    if not any_pair:
        print("  (no comparable pair found)")

    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[write] {args.csv}")

    print("\nNote: these are validation-split metrics from training logs. The test-dev "
          "numbers reported in the manuscript come from eval_testdev.py (pycocotools).")

    if incomplete:
        print("\n[FATAL] configurations below the expected seed count: "
              + ", ".join(f"{b} ({n})" for b, n in incomplete))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
