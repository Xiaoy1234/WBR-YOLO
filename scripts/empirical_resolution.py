r"""Estimate the resolving power of a matched-seed comparison.

The script reads per-run metrics, forms paired treatment-minus-control effects across
matched seeds, and reports:

* the sample standard deviation of those paired effects;
* the Student-t 95% confidence half-width for their mean; and
* the exact two-sided 80%-power minimum detectable effect (MDE), conditional on the
  observed standard deviation, obtained from the noncentral t distribution.

No model training or inference is performed.

Example
-------
::

    python scripts/empirical_resolution.py \
        --csv results/core_3seed_testdev_maxdets100.csv \
        --treatment V02_p2 --control V01_baseline \
        --metric AP50-95 --out results/empirical_resolution.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct, t


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--csv", required=True, help="per-run CSV with a run column")
    parser.add_argument("--treatment", default="V02_p2")
    parser.add_argument("--control", default="V01_baseline")
    parser.add_argument("--metric", default="AP50-95")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.80)
    parser.add_argument("--out", default="results/empirical_resolution.json")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_paired_effects(
    path: Path, treatment: str, control: str, metric: str
) -> tuple[list[int], list[float]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "run" not in rows[0] or metric not in rows[0]:
        raise SystemExit(f"{path} must contain columns 'run' and '{metric}'")

    values = {row["run"]: float(row[metric]) for row in rows}
    seeds = []
    effects = []
    for seed in (1, 2, 42):
        tr = f"{treatment}_s{seed}"
        co = f"{control}_s{seed}"
        if tr in values and co in values:
            seeds.append(seed)
            effects.append(values[tr] - values[co])
    if len(effects) < 2:
        raise SystemExit(
            f"need at least two matched seeds for {treatment} - {control}; "
            f"found {len(effects)}"
        )
    return seeds, effects


def exact_mde(se: float, df: int, alpha: float, target_power: float) -> tuple[float, float]:
    """Return (MDE, noncentrality) for a two-sided one-sample t test."""
    critical = float(t.ppf(1.0 - alpha / 2.0, df))

    def achieved_power(ncp: float) -> float:
        return float(nct.sf(critical, df, ncp) + nct.cdf(-critical, df, ncp))

    lower = 0.0
    upper = 0.5
    while upper <= 50.0:
        value = achieved_power(upper)
        if np.isfinite(value) and value >= target_power:
            break
        lower = upper
        upper += 0.5
    else:
        raise RuntimeError("could not bracket the noncentral-t power solution")

    ncp = float(brentq(lambda x: achieved_power(x) - target_power, lower, upper))
    return ncp * se, ncp


def main() -> None:
    args = parse_args()
    if not 0 < args.alpha < 1:
        raise SystemExit("--alpha must be between 0 and 1")
    if not 0 < args.power < 1:
        raise SystemExit("--power must be between 0 and 1")

    source = Path(args.csv)
    seeds, effects = read_paired_effects(
        source, args.treatment, args.control, args.metric
    )
    n = len(effects)
    df = n - 1
    mean = statistics.mean(effects)
    sd = statistics.stdev(effects)
    se = sd / math.sqrt(n)
    t_critical = float(t.ppf(1.0 - args.alpha / 2.0, df))
    half_width = t_critical * se
    mde, ncp = exact_mde(se, df, args.alpha, args.power)

    result = {
        "comparison": f"{args.treatment} - {args.control}",
        "metric": args.metric,
        "seeds": seeds,
        "paired_effects": effects,
        "n_pairs": n,
        "degrees_of_freedom": df,
        "mean_effect": mean,
        "sample_standard_deviation": sd,
        "standard_error": se,
        "alpha_two_sided": args.alpha,
        "t_critical": t_critical,
        "confidence_half_width": half_width,
        "target_power": args.power,
        "mde_method": "exact noncentral-t power conditional on observed sample SD",
        "noncentrality_at_mde": ncp,
        "minimum_detectable_effect": mde,
        "source_csv": str(source),
        "source_sha256": file_sha256(source),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"comparison: {result['comparison']} ({args.metric})")
    print("paired effects: " + ", ".join(f"{100*x:+.3f} pp" for x in effects))
    print(f"sample SD: {100*sd:.3f} pp; SE: {100*se:.3f} pp; df={df}")
    print(f"95% half-width: {100*half_width:.3f} pp")
    print(f"{100*args.power:.0f}% exact conditional MDE: {100*mde:.3f} pp")
    print(f"[write] {out}")


if __name__ == "__main__":
    main()
