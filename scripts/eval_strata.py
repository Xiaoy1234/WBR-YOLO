r"""Scene-stratified robustness: repeat the paired sequence bootstrap inside strata.

The 61 VisDrone test-dev sequences are split into terciles along three axes computed
from the data itself (no manual scene labels):

  density  sequence median number of ground-truth boxes per image
  lumin    sequence median mean grayscale intensity
  scale    sequence median sqrt(box area) in pixels, a proxy for flight altitude

Within each stratum the resampling pool is restricted to that stratum's sequences;
everything else -- ground truth, evaluator, detection limit, paired resampling -- is
identical to the full-set analysis.

Interpretation limits
---------------------
Strata along different axes overlap substantially and every stratum reuses images from
the full-set analysis, so these are not independent replications. With 20-21
heterogeneous sequences per stratum the intervals are descriptive; no multiplicity
correction is applied and the results do not support ranking effects across strata.
Within-dataset stratification is also not a substitute for cross-dataset validation.

Runs entirely from cached predictions -- no GPU and no checkpoints required.

Example
-------
    python scripts/eval_strata.py --images /data/VisDrone/images/test
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import seq_bootstrap as S

PAIRS = [
    ("V02_p2_s42", "V01_baseline_s42", "P2 - baseline"),
    ("V12_fsca_s42", "V02_p2_s42", "WBR - P2"),
    ("V12_fsca_s42", "V01_baseline_s42", "WBR - baseline"),
]
AXES = ["density", "lumin", "scale"]
# Neutral tercile names: the cut points come from the data, not from manual day/night
# labelling. The darkest tercile does contain night sequences, but its upper bound is
# well into daylight, so calling it "night" would overstate what the split encodes.
AXIS_LABELS = {
    "density": ["sparse", "medium", "dense"],
    "lumin": ["dark", "medium", "bright"],
    "scale": ["small", "medium", "large"],
}


def image_stats(images, gt_dict):
    """Per-image box count, mean grayscale intensity, and per-box sqrt(area).

    Grayscale uses PIL's JPEG draft mode to decode at roughly 1/8 scale: this finishes
    1,610 images in seconds and does not change the relative ordering of brightness.
    """
    from PIL import Image

    n_gt = defaultdict(int)
    sq_areas = defaultdict(list)
    for a in gt_dict["annotations"]:
        n_gt[a["image_id"]] += 1
        sq_areas[a["image_id"]].append(float(np.sqrt(max(a["area"], 0.0))))

    lum = {}
    for i, ip in enumerate(images):
        with Image.open(ip) as im:
            im.draft("L", (im.size[0] // 8, im.size[1] // 8))
            lum[i] = float(np.asarray(im.convert("L"), dtype=np.float32).mean())
    return n_gt, lum, sq_areas


def seq_features(img_seq, n_gt, lum, sq_areas):
    """Aggregate per-image quantities to sequence medians (the resampling unit)."""
    by_seq = defaultdict(lambda: {"n": [], "l": [], "s": []})
    for iid, sq in img_seq.items():
        by_seq[sq]["n"].append(n_gt.get(iid, 0))
        by_seq[sq]["l"].append(lum[iid])
        by_seq[sq]["s"].extend(sq_areas.get(iid, []))
    feats = {}
    for sq, d in by_seq.items():
        feats[sq] = {
            "density": float(np.median(d["n"])),
            "lumin": float(np.median(d["l"])),
            "scale": float(np.median(d["s"])) if d["s"] else float("nan"),
            "n_img": len(d["n"]),
        }
    return feats


def terciles(feats, axis):
    """Rank sequences on one axis and split into three groups (0=low, 1=mid, 2=high).

    Ties on a cut point are assigned by rank, so group sizes stay as even as the
    sequence count allows (61 sequences -> 20 / 20 / 21).
    """
    vals = sorted((f[axis], sq) for sq, f in feats.items())
    n = len(vals)
    cuts = [n // 3, 2 * n // 3]
    groups = {0: [], 1: [], 2: []}
    for rank, (_, sq) in enumerate(vals):
        groups[0 if rank < cuts[0] else (1 if rank < cuts[1] else 2)].append(sq)
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_common_args(ap)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = S.list_images(args.images)
    strict_split = not args.allow_nonstandard_split
    gt_dict, img_seq = S.build_gt(images, strict_labels=strict_split)
    S.validate_visdrone_testdev(images, img_seq, strict=strict_split)
    print(f"=== VisDrone test-dev: {len(images)} images / "
          f"{len(set(img_seq.values()))} sequences ===")
    print(f"    evaluator=pycocotools  maxDets={args.max_dets}  N_boot={args.nboot}")

    print("[1/4] per-image statistics (box count / luminance / box scale) ...")
    n_gt, lum, sq_areas = image_stats(images, gt_dict)
    feats = seq_features(img_seq, n_gt, lum, sq_areas)

    seq_imgs = defaultdict(list)
    for iid, sq in img_seq.items():
        seq_imgs[sq].append(iid)

    f_seqs = out_dir / "strata_seqs.csv"
    with open(f_seqs, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "n_img", "density_median_gt",
                    "lumin_median_gray", "scale_median_sqrt_area"])
        for sq in sorted(feats):
            d = feats[sq]
            w.writerow([sq[0], d["n_img"], f"{d['density']:.1f}",
                        f"{d['lumin']:.2f}", f"{d['scale']:.2f}"])
    print(f"      -> {f_seqs}")

    print("[2/4] evaluating each model once (evalImgs reused for every stratum) ...")
    runs = sorted({r for p in PAIRS for r in p[:2]})
    evs = {}
    for r in runs:
        preds = S.load_or_predict(
            r, images, args.cache, args.runs, imgsz=args.imgsz,
            max_det=args.prediction_max_det, scoring_max_dets=args.max_dets,
        )
        evs[r] = S.make_eval(gt_dict, preds, max_dets=args.max_dets)
        print(f"      {r} ok")

    print("[3/4] stratified paired bootstrap ...")
    rows = []
    for axis in AXES:
        groups = terciles(feats, axis)
        for gi, seqs in groups.items():
            pos = [iid for sq in seqs for iid in seq_imgs[sq]]
            # One resample set per stratum, shared by all three pairs -> strictly paired.
            samples, _ = S.bootstrap_samples(img_seq, args.nboot, args.boot_seed,
                                             restrict_sequences=seqs)
            vals = [feats[sq][axis] for sq in seqs]
            rng_txt = f"{min(vals):.1f}-{max(vals):.1f}"
            point = {r: S.map_on_positions(evs[r], pos) for r in runs}
            boot = {r: [S.map_on_positions(evs[r], s) for s in samples] for r in runs}
            for a, b, label in PAIRS:
                d = point[a] - point[b]
                lo, hi = S.percentile_ci([x - y for x, y in zip(boot[a], boot[b])])
                excl = not (lo <= 0 <= hi)
                rows.append({
                    "axis": axis, "stratum": AXIS_LABELS[axis][gi], "value_range": rng_txt,
                    "n_seq": len(seqs), "n_img": len(pos), "pair": label,
                    "max_dets": args.max_dets,
                    "AP_a": f"{point[a]:.4f}", "AP_b": f"{point[b]:.4f}",
                    "delta": f"{d:+.4f}", "ci95_lo": f"{lo:+.4f}", "ci95_hi": f"{hi:+.4f}",
                    "interval_excludes_zero": "yes" if excl else "no",
                })
                print(f"      [{axis}/{AXIS_LABELS[axis][gi]} {rng_txt}] "
                      f"{len(seqs)} seq {len(pos)} img  {label}: "
                      f"delta={d:+.4f} CI=[{lo:+.4f},{hi:+.4f}]")

    print("[4/4] writing ...")
    f_pairs = out_dir / "strata_pairs.csv"
    with open(f_pairs, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"      -> {f_pairs} ({len(rows)} rows, n_boot={args.nboot})")
    print("Note: strata overlap across axes and reuse images from the full-set "
          "analysis; intervals are descriptive and uncorrected for multiplicity.")


if __name__ == "__main__":
    main()
