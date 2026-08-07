r"""Shared evaluation core: pycocotools scoring + sequence-level bootstrap resampling.

VisDrone2019-DET test-dev consists of 1,610 images drawn from 61 video sequences, so
adjacent frames are strongly correlated. The effective sample size is the number of
*sequences*, not the number of images. Every interval reported in the manuscript is
therefore obtained by resampling sequences with replacement and recomputing the metric
from cached per-image predictions.

Correctness note (important)
----------------------------
An earlier implementation expressed the resample through ``COCOeval.params.imgIds``.
That is wrong: ``imgIds`` is de-duplicated internally, which silently degrades a
with-replacement sequence bootstrap into a without-replacement image subsample and
yields intervals that are too narrow. The COCOeval interface cannot express a
resample containing repeated images.

The implementation below instead calls ``evaluate()`` once to obtain the per-image
``evalImgs`` structures, then performs its own weighted ``accumulate`` in
:func:`map_on_positions`, indexing ``evalImgs`` by a position list that may contain
repeats. This reproduces the pycocotools TP/FP -> AP mathematics exactly while
supporting genuine with-replacement resampling. :func:`self_check` verifies that the
custom accumulate reproduces the standard ``summarize()`` value on the full set.

Detection-count convention
--------------------------
``max_dets`` is exposed on every entry point. The manuscript's main tables use the
COCOeval default of 100; VisDrone dense scenes routinely contain more objects than
that, so 300 and 500 are also supported and are recommended for sensitivity analysis.
Whatever value is passed is applied *before* ``evaluate()``, so both the standard
``summarize()`` statistics and the bootstrap use the same limit.
"""

from __future__ import annotations

import contextlib
import io
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Running "python scripts/eval_testdev.py" places scripts/ on sys.path but not the
# repository root, so the wbr_yolo package -- needed to register the custom module
# before a WBR checkpoint can be unpickled -- would not be importable. Add the root
# explicitly so the entry points work from any working directory.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

VISDRONE_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
VISDRONE_CATEGORIES = {i: n for i, n in enumerate(VISDRONE_NAMES)}

DEFAULT_MAX_DETS = 100
DEFAULT_IMGSZ = 1280
DEFAULT_NBOOT = 1000
DEFAULT_BOOTSTRAP_SEED = 42


def sequence_of(file_name: str) -> tuple:
    """VisDrone test-dev sequence key: the part of the file name before the first '_'."""
    return (file_name.split("_")[0],)


def list_images(images_dir) -> list:
    """Return the sorted list of test-dev image paths (forward slashes throughout)."""
    d = Path(images_dir)
    if not d.exists():
        raise SystemExit(f"image directory not found: {d}")
    imgs = sorted(p.as_posix() for p in d.glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"no .jpg images under {d}")
    return imgs


def build_gt(images, names=None, seq_fn=sequence_of):
    """Convert YOLO-format labels into a COCO ground-truth dict.

    ``category_id`` is ``class_index + 1`` so that no category uses id 0.
    Labels are resolved by replacing ``/images/`` with ``/labels/`` in the image path.

    Returns ``(gt_dict, img_seq)`` where ``img_seq`` maps image index -> sequence key.
    """
    from PIL import Image

    names = VISDRONE_CATEGORIES if names is None else names
    coco_images, annotations, img_seq = [], [], {}
    ann_id = 1
    for i, ip in enumerate(images):
        w, h = Image.open(ip).size
        coco_images.append({"id": i, "file_name": ip, "width": w, "height": h})
        img_seq[i] = seq_fn(os.path.basename(ip))
        lp = ip.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        if os.path.exists(lp):
            for ln in Path(lp).read_text(encoding="utf-8").splitlines():
                t = ln.split()
                if len(t) < 5:
                    continue
                c, cx, cy, bw, bh = (float(t[0]), float(t[1]), float(t[2]),
                                     float(t[3]), float(t[4]))
                x, y, ww, hh = (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h
                annotations.append({
                    "id": ann_id, "image_id": i, "category_id": int(c) + 1,
                    "bbox": [x, y, ww, hh], "area": ww * hh, "iscrowd": 0,
                })
                ann_id += 1
    cats = [{"id": k + 1, "name": v} for k, v in names.items()]
    return {"images": coco_images, "annotations": annotations, "categories": cats}, img_seq


def predict_coco(model, images, imgsz=DEFAULT_IMGSZ, conf=0.001, iou=0.7, max_det=300):
    """Run inference over the image list and return COCO-format detections.

    ``max_det`` here is the *detector's* per-image output cap and is independent of the
    ``max_dets`` used at scoring time. The manuscript generates predictions with 300 and
    scores them at 100; a cache produced with 300 can therefore be rescored at any
    limit up to 300 without re-running inference.
    """
    preds = []
    for i, ip in enumerate(images):
        r = model.predict(ip, imgsz=imgsz, conf=conf, iou=iou,
                          max_det=max_det, verbose=False)[0]
        for b, s, c in zip(r.boxes.xyxy.cpu().tolist(),
                           r.boxes.conf.cpu().tolist(),
                           r.boxes.cls.cpu().tolist()):
            preds.append({
                "image_id": i, "category_id": int(c) + 1,
                "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s),
            })
    return preds


def make_eval(gt_dict, preds, max_dets=DEFAULT_MAX_DETS):
    """Build a COCOeval and call ``evaluate()`` once (no accumulate).

    ``maxDets`` is set before ``evaluate()`` so that the per-image ``evalImgs`` used by
    the bootstrap and the standard ``summarize()`` statistics share one convention.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    gt.dataset = gt_dict
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    dt = gt.loadRes(preds)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.maxDets = [1, 10, int(max_dets)]
    with contextlib.redirect_stdout(io.StringIO()):
        ev.evaluate()
    return ev


def full_stats(ev):
    """Standard full-set ``accumulate() + summarize()``; returns the 12 COCO stats.

    Order: [AP, AP50, AP75, AP_S, AP_M, AP_L, AR1, AR10, AR100, AR_S, AR_M, AR_L].
    This mutates ``ev.eval`` but leaves ``ev.evalImgs`` untouched, so the bootstrap
    can still run afterwards.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        ev.accumulate()
        ev.summarize()
    return list(ev.stats)


def per_class_ap(ev, names=None):
    """Per-class AP and AP_small, sliced out of ``ev.eval['precision']``.

    Do NOT compute this by mutating ``params.catIds`` and calling ``accumulate()``
    again: pycocotools indexes ``evalImgs`` by the *enumeration position* of the new
    catIds, which makes every class collapse onto the first one. Slice the
    ``[T, R, K, A, M]`` precision array along K instead.
    """
    names = VISDRONE_CATEGORIES if names is None else names
    pr = ev.eval["precision"]
    out = {}
    for k, name in names.items():
        def _ap(a_idx, _k=k):
            s = pr[:, :, _k, a_idx, -1]
            s = s[s > -1]
            return float(s.mean()) if s.size else float("nan")
        out[name] = {"AP": _ap(0), "AP_small": _ap(1)}
    return out


def map_on_positions(ev, pos):
    """Recompute AP50-95 (area='all', maxDets=params.maxDets[-1]) over image positions.

    ``pos`` is a list of image indices that MAY CONTAIN REPEATS -- this is what makes a
    true with-replacement bootstrap possible. The body reproduces the pycocotools
    accumulate mathematics rather than calling it, because COCOeval cannot express a
    repeated-image evaluation set.
    """
    p = ev.params
    pe = ev._paramsEval
    T = len(p.iouThrs)
    R = len(p.recThrs)
    rec_thrs = np.asarray(p.recThrs)
    I0 = len(pe.imgIds)
    A0 = len(pe.areaRng)
    K = len(pe.catIds)
    a0 = 0                          # area range 'all'
    maxDet = p.maxDets[-1]
    ap_vals = []
    for k0 in range(K):
        base = k0 * A0 * I0 + a0 * I0
        E = [ev.evalImgs[base + i] for i in pos]
        E = [e for e in E if e is not None]
        if not E:
            continue
        dtScores = np.concatenate([e["dtScores"][0:maxDet] for e in E])
        inds = np.argsort(-dtScores, kind="mergesort")
        dtm = np.concatenate([e["dtMatches"][:, 0:maxDet] for e in E], axis=1)[:, inds]
        dtIg = np.concatenate([e["dtIgnore"][:, 0:maxDet] for e in E], axis=1)[:, inds]
        gtIg = np.concatenate([e["gtIgnore"] for e in E])
        npig = int(np.count_nonzero(gtIg == 0))
        if npig == 0:
            continue
        tps = np.logical_and(dtm, np.logical_not(dtIg))
        fps = np.logical_and(np.logical_not(dtm), np.logical_not(dtIg))
        tp_sum = np.cumsum(tps, axis=1).astype(np.float64)
        fp_sum = np.cumsum(fps, axis=1).astype(np.float64)
        for t in range(T):
            tp = tp_sum[t]
            fp = fp_sum[t]
            rc = tp / npig
            pr = (tp / (fp + tp + np.spacing(1))).tolist()
            nd = len(pr)
            for i in range(nd - 1, 0, -1):      # precision envelope (monotonic)
                if pr[i] > pr[i - 1]:
                    pr[i - 1] = pr[i]
            q = np.zeros((R,))
            idx = np.searchsorted(rc, rec_thrs, side="left")
            for ri, pi in enumerate(idx):
                if pi < nd:
                    q[ri] = pr[pi]
            ap_vals.append(q.mean())            # AP for (category k0, IoU threshold t)
    return float(np.mean(ap_vals)) if ap_vals else float("nan")


def self_check(ev, img_seq, reference_ap, tol=1e-3):
    """Verify the custom accumulate reproduces ``summarize()`` on the full image set."""
    got = map_on_positions(ev, list(img_seq.keys()))
    ok = abs(got - reference_ap) <= tol
    if not ok:
        print(f"  [warn] custom accumulate self-check off by "
              f"{abs(got - reference_ap):.5f} ({got:.4f} vs {reference_ap:.4f}); "
              f"intervals should be treated as indicative only")
    return ok, got


def bootstrap_samples(img_seq, nboot=DEFAULT_NBOOT, seed=DEFAULT_BOOTSTRAP_SEED,
                      restrict_sequences=None):
    """Draw ``nboot`` sequence-level with-replacement resamples of image positions.

    All model pairs share one sample set so that differences are strictly paired.
    ``restrict_sequences`` limits the resampling pool to one stratum.

    Returns ``(samples, n_sequences)``.
    """
    seq_imgs = defaultdict(list)
    for iid, sq in img_seq.items():
        seq_imgs[sq].append(iid)
    seqs = sorted(seq_imgs) if restrict_sequences is None else sorted(restrict_sequences)
    if not seqs:
        raise ValueError("empty sequence pool")
    rng = random.Random(seed)
    samples = []
    for _ in range(nboot):
        drawn = [seqs[rng.randrange(len(seqs))] for _ in range(len(seqs))]
        samples.append([iid for sq in drawn for iid in seq_imgs[sq]])
    return samples, len(seqs)


def percentile_ci(vals, lo=0.025, hi=0.975):
    """Percentile interval, ignoring NaNs. Returns ``(lo, hi)``."""
    v = sorted(x for x in vals if x == x)
    if not v:
        return float("nan"), float("nan")
    n = len(v)
    return v[int(lo * n)], v[int(hi * n)]


def load_or_predict(run, images, cache_dir, runs_dir, imgsz=DEFAULT_IMGSZ,
                    max_det=300, weights_name="best.pt"):
    """Return cached per-image predictions for ``run``, running inference if absent.

    Caching means every downstream analysis -- rescoring at another ``max_dets``,
    stratification, additional bootstrap replicates -- needs no GPU.
    """
    import json

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_f = cache_dir / f"{run}_testdev.json"
    if cache_f.exists():
        print(f"[{run}] using cached predictions")
        return json.loads(cache_f.read_text(encoding="utf-8"))

    weights = Path(runs_dir) / run / "weights" / weights_name
    if not weights.exists():
        raise SystemExit(f"[{run}] no cache at {cache_f} and no weights at {weights}")
    print(f"[{run}] running inference ...")
    import wbr_yolo  # noqa: F401  registers the WBR module so checkpoints unpickle
    from ultralytics import YOLO

    preds = predict_coco(YOLO(str(weights)), images, imgsz=imgsz, max_det=max_det)
    cache_f.write_text(json.dumps(preds), encoding="utf-8")
    print(f"[{run}] cached -> {cache_f}")
    return preds


def add_common_args(parser):
    """CLI options shared by every evaluation entry point."""
    parser.add_argument("--images", required=True,
                        help="VisDrone test-dev image directory (1,610 .jpg files)")
    parser.add_argument("--runs", default="runs",
                        help="directory holding <run>/weights/best.pt")
    parser.add_argument("--cache", default="preds_cache",
                        help="directory for per-image prediction caches")
    parser.add_argument("--out", default="results_out", help="output directory")
    parser.add_argument("--max-dets", type=int, default=DEFAULT_MAX_DETS,
                        help="scoring detection limit (manuscript main tables use 100; "
                             "300 and 500 are supported for sensitivity analysis)")
    parser.add_argument("--nboot", type=int, default=DEFAULT_NBOOT,
                        help="number of bootstrap replicates")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--boot-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED,
                        help="RNG seed for the resampling scheme (shared across pairs)")
    return parser
