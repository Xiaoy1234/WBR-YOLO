r"""Regression-check generalized COCO stats at maxDets 100 and 300.

The stock ``COCOeval.summarize()`` uses a literal maxDets=100 for its first AP
entry.  This test confirms that :func:`seq_bootstrap.full_stats` agrees with the
stock summary at 100 and, at 300, replaces only that stale ``-1`` sentinel while
the remaining entries still agree.  It uses a frozen prediction cache and never
runs inference.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

import seq_bootstrap as S


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--run", default="V01_baseline_s42")
    parser.add_argument("--out", default="results/full_stats_selftest.json")
    return parser.parse_args()


def legacy_summary(ev) -> list[float]:
    with contextlib.redirect_stdout(io.StringIO()):
        ev.summarize()
    return np.asarray(ev.stats, dtype=np.float64).tolist()


def main() -> None:
    args = parse_args()
    images = S.list_images(args.images)
    gt_dict, img_seq = S.build_gt(images, strict_labels=True)
    S.validate_visdrone_testdev(images, img_seq, strict=True)
    cache_file = Path(args.cache) / f"{args.run}_testdev.json"
    if not cache_file.exists():
        raise SystemExit(f"prediction cache not found: {cache_file}")
    predictions = json.loads(cache_file.read_text(encoding="utf-8"))

    checks = {}
    for max_dets in (100, 300):
        ev = S.make_eval(gt_dict, predictions, max_dets=max_dets)
        generalized = np.asarray(S.full_stats(ev), dtype=np.float64)
        precision = np.asarray(ev.eval["precision"], dtype=np.float64)
        all_area_index = list(ev.params.areaRngLbl).index("all")
        valid_precision = precision[:, :, :, all_area_index, -1]
        valid_precision = valid_precision[valid_precision > -1]
        direct_ap = float(valid_precision.mean())
        legacy = np.asarray(legacy_summary(ev), dtype=np.float64)

        if max_dets == 100:
            compared_indices = list(range(12))
        else:
            if legacy[0] != -1.0:
                raise SystemExit(
                    "expected stock summarize() AP sentinel -1 at maxDets=300"
                )
            compared_indices = list(range(1, 12))
        max_legacy_diff = float(
            np.max(np.abs(generalized[compared_indices] - legacy[compared_indices]))
        )
        direct_ap_diff = abs(float(generalized[0]) - direct_ap)
        if max_legacy_diff > 1e-12 or direct_ap_diff > 1e-12:
            raise SystemExit(
                f"full_stats regression failed at maxDets={max_dets}: "
                f"legacy_diff={max_legacy_diff:.3e}, direct_AP_diff={direct_ap_diff:.3e}"
            )
        if not np.all(np.isfinite(generalized)) or np.any(generalized == -1.0):
            raise SystemExit(f"invalid generalized stats at maxDets={max_dets}")

        checks[str(max_dets)] = {
            "generalized_stats": generalized.tolist(),
            "legacy_stats": legacy.tolist(),
            "legacy_indices_compared": compared_indices,
            "max_absolute_diff_on_comparable_entries": max_legacy_diff,
            "direct_precision_tensor_AP": direct_ap,
            "direct_AP_absolute_diff": direct_ap_diff,
            "passed": True,
        }
        print(
            f"[ok] maxDets={max_dets}: AP={generalized[0]:.6f}, "
            f"AP50={generalized[1]:.6f}, AP_S={generalized[3]:.6f}, "
            f"max comparable diff={max_legacy_diff:.2e}"
        )

    result = {
        "run": args.run,
        "n_images": len(images),
        "n_sequences": len(set(img_seq.values())),
        "cache": str(cache_file.resolve()),
        "checks": checks,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[write] {out}")


if __name__ == "__main__":
    main()
