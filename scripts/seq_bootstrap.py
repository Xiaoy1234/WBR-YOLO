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
``max_dets`` is exposed on every entry point. With ``useCats=1``, COCOeval
applies this cap per image and category; it is not a class-agnostic per-image budget.
The manuscript's main tables use 100. The archived caches used for this analysis were generated
with a class-agnostic detector ``max_det=300``, so they can be rescored only at
COCOeval limits up to 300. A 500 analysis requires newly generated predictions whose
declared detector cap is at least 500.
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
BOOTSTRAP_METRICS = ("AP50-95", "AP50", "AP_S")
METRIC_STAT_INDEX = {"AP50-95": 0, "AP50": 1, "AP_S": 3}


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


def build_gt(images, names=None, seq_fn=sequence_of, strict_labels=True):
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
        if not os.path.exists(lp):
            if strict_labels:
                raise FileNotFoundError(f"ground-truth label file not found: {lp}")
            continue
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


def validate_visdrone_testdev(images, img_seq, strict=True):
    """Require the canonical 1,610-image / 61-sequence test-dev split by default."""
    n_image = len(images)
    n_sequence = len(set(img_seq.values()))
    if strict and (n_image != 1610 or n_sequence != 61):
        raise SystemExit(
            "non-canonical VisDrone test-dev split: "
            f"expected 1610 images / 61 sequences, got {n_image} / {n_sequence}; "
            "pass --allow-nonstandard-split only for an intentional non-manuscript run"
        )
    return n_image, n_sequence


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

    ``maxDets`` is set before ``evaluate()`` so that the per-image/category
    ``evalImgs`` used by the bootstrap and standard statistics share one convention.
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
    """Accumulate and return 12 COCO stats at the evaluator's actual maxDets.

    ``COCOeval.summarize()`` hard-codes maxDets=100 for AP and must not be used
    after setting a different cap. This function slices ``precision`` and ``recall``
    directly. Order: AP, AP50, AP75, AP_S, AP_M, AP_L, AR@first maxDet,
    AR@second maxDet, AR@last maxDet, AR_S, AR_M, AR_L.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        ev.accumulate()

    p = ev.params
    precision = ev.eval["precision"]
    recall = ev.eval["recall"]
    area_labels = list(p.areaRngLbl)

    def mean_valid(values):
        values = np.asarray(values)
        values = values[values > -1]
        return float(values.mean()) if values.size else -1.0

    def ap(area_label="all", iou_threshold=None):
        area_index = area_labels.index(area_label)
        values = precision[:, :, :, area_index, -1]
        if iou_threshold is not None:
            indices = np.flatnonzero(
                np.isclose(p.iouThrs, iou_threshold, rtol=0.0, atol=1e-12)
            )
            if len(indices) != 1:
                return -1.0
            values = values[int(indices[0])]
        return mean_valid(values)

    def ar(area_label="all", max_det_index=-1):
        area_index = area_labels.index(area_label)
        return mean_valid(recall[:, :, area_index, max_det_index])

    stats = [
        ap(), ap(iou_threshold=0.50), ap(iou_threshold=0.75),
        ap("small"), ap("medium"), ap("large"),
        ar(max_det_index=0), ar(max_det_index=1), ar(max_det_index=-1),
        ar("small"), ar("medium"), ar("large"),
    ]
    ev.stats = np.asarray(stats, dtype=np.float64)
    return stats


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


def _ap_by_iou_on_positions(ev, pos, area_label):
    """Return one AP value per IoU threshold for an area range.

    ``pos`` is a list of image positions that MAY CONTAIN REPEATS. The calculation
    reproduces the precision-envelope and 101-point interpolation performed by
    ``COCOeval.accumulate`` while retaining repeated images. Invalid category/area
    combinations are omitted in the same way as precision entries equal to ``-1``.
    """
    p = ev.params
    pe = ev._paramsEval
    T = len(p.iouThrs)
    R = len(p.recThrs)
    rec_thrs = np.asarray(p.recThrs)
    I0 = len(pe.imgIds)
    A0 = len(pe.areaRng)
    K = len(pe.catIds)
    try:
        a0 = list(pe.areaRngLbl).index(area_label)
    except ValueError as exc:
        raise ValueError(f"unknown COCO area range {area_label!r}") from exc
    maxDet = p.maxDets[-1]
    ap_by_iou = [[] for _ in range(T)]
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
        rc = tp_sum / npig
        pr = tp_sum / (fp_sum + tp_sum + np.spacing(1))
        pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
        nd = pr.shape[1]
        for t in range(T):
            q = np.zeros((R,))
            idx = np.searchsorted(rc[t], rec_thrs, side="left")
            valid = idx < nd
            q[valid] = pr[t, idx[valid]]
            ap_by_iou[t].append(q.mean())
    return np.asarray([
        float(np.mean(vals)) if vals else float("nan") for vals in ap_by_iou
    ], dtype=np.float64)


def _canonical_metric_name(metric):
    key = str(metric).strip().upper().replace("_", "-")
    aliases = {
        "AP": "AP50-95", "MAP": "AP50-95", "MAP50-95": "AP50-95",
        "AP50-95": "AP50-95", "AP50": "AP50", "MAP50": "AP50",
        "AP-S": "AP_S", "APS": "AP_S", "AP-SMALL": "AP_S",
    }
    if key not in aliases:
        raise ValueError(f"unsupported bootstrap metric {metric!r}; "
                         f"choose from {BOOTSTRAP_METRICS}")
    return aliases[key]


def metrics_on_positions(ev, pos, metrics=BOOTSTRAP_METRICS):
    """Recompute selected COCO AP metrics over possibly repeated image positions.

    Supported metrics are AP50-95 (all areas/all IoUs), AP50 (all areas/IoU 0.50),
    and AP_S (small area/all IoUs). AP50-95 and AP50 share one accumulate pass.
    """
    requested = tuple(dict.fromkeys(_canonical_metric_name(m) for m in metrics))
    need_all = any(m in {"AP50-95", "AP50"} for m in requested)
    all_by_iou = (_ap_by_iou_on_positions(ev, pos, "all") if need_all else None)
    small_by_iou = (_ap_by_iou_on_positions(ev, pos, "small")
                    if "AP_S" in requested else None)

    out = {}
    if "AP50-95" in requested:
        out["AP50-95"] = float(np.nanmean(all_by_iou))
    if "AP50" in requested:
        iou = np.asarray(ev.params.iouThrs, dtype=np.float64)
        at_50 = np.flatnonzero(np.isclose(iou, 0.50, rtol=0.0, atol=1e-12))
        if len(at_50) != 1:
            raise ValueError("COCO evaluator does not contain exactly one IoU=0.50 threshold")
        out["AP50"] = float(all_by_iou[int(at_50[0])])
    if "AP_S" in requested:
        out["AP_S"] = float(np.nanmean(small_by_iou))
    return out


def prepare_sequence_accumulator(ev, img_seq, metrics=BOOTSTRAP_METRICS):
    """Pre-sort per-detection TP/FP events for fast sequence-weighted bootstrap."""
    requested = tuple(dict.fromkeys(_canonical_metric_name(m) for m in metrics))
    p = ev.params
    pe = ev._paramsEval
    T = len(p.iouThrs)
    I0 = len(pe.imgIds)
    A0 = len(pe.areaRng)
    K = len(pe.catIds)
    max_det = p.maxDets[-1]

    sequence_keys = tuple(sorted(set(img_seq.values())))
    sequence_index = {key: i for i, key in enumerate(sequence_keys)}
    position_sequence = np.asarray(
        [sequence_index[img_seq[image_id]] for image_id in pe.imgIds],
        dtype=np.int16,
    )
    area_labels = []
    if any(m in {"AP50-95", "AP50"} for m in requested):
        area_labels.append("all")
    if "AP_S" in requested:
        area_labels.append("small")

    areas = {}
    for area_label in area_labels:
        try:
            area_index = list(pe.areaRngLbl).index(area_label)
        except ValueError as exc:
            raise ValueError(f"unknown COCO area range {area_label!r}") from exc
        records = []
        for category_index in range(K):
            base = category_index * A0 * I0 + area_index * I0
            score_parts, sequence_parts = [], []
            match_parts, ignore_parts = [], []
            gt_counts = np.zeros(len(sequence_keys), dtype=np.int32)
            for image_position in range(I0):
                item = ev.evalImgs[base + image_position]
                if item is None:
                    continue
                seq_index = int(position_sequence[image_position])
                gt_counts[seq_index] += int(
                    np.count_nonzero(np.asarray(item["gtIgnore"]) == 0)
                )
                scores = np.asarray(item["dtScores"])[:max_det]
                n_detection = len(scores)
                if n_detection == 0:
                    continue
                score_parts.append(scores)
                sequence_parts.append(
                    np.full(n_detection, seq_index, dtype=np.int16)
                )
                match_parts.append(
                    np.asarray(item["dtMatches"])[:, :n_detection]
                )
                ignore_parts.append(
                    np.asarray(item["dtIgnore"])[:, :n_detection]
                )

            if score_parts:
                scores = np.concatenate(score_parts)
                order = np.argsort(-scores, kind="mergesort")
                det_sequence = np.concatenate(sequence_parts)[order]
                matches = np.concatenate(match_parts, axis=1)[:, order]
                ignored = np.concatenate(ignore_parts, axis=1)[:, order]
                tps = np.logical_and(matches, np.logical_not(ignored))
                fps = np.logical_and(np.logical_not(matches), np.logical_not(ignored))
            else:
                det_sequence = np.empty(0, dtype=np.int16)
                tps = np.empty((T, 0), dtype=np.bool_)
                fps = np.empty((T, 0), dtype=np.bool_)
            records.append({
                "det_sequence": det_sequence,
                "tps": tps,
                "fps": fps,
                "gt_counts": gt_counts,
            })
        areas[area_label] = records

    return {
        "sequence_keys": sequence_keys,
        "iou_thrs": np.asarray(p.iouThrs, dtype=np.float64),
        "rec_thrs": np.asarray(p.recThrs, dtype=np.float64),
        "areas": areas,
        "metrics": requested,
        "n_categories": K,
    }


def metric_on_positions(ev, pos, metric="AP50-95"):
    """Return one supported metric over possibly repeated image positions."""
    canonical = _canonical_metric_name(metric)
    return metrics_on_positions(ev, pos, (canonical,))[canonical]


def map_on_positions(ev, pos):
    """Backward-compatible AP50-95 wrapper used by existing evaluation scripts."""
    return metric_on_positions(ev, pos, "AP50-95")


def self_check(ev, img_seq, reference_ap, tol=1e-3):
    """Verify the custom accumulate reproduces ``summarize()`` on the full image set."""
    got = map_on_positions(ev, list(img_seq.keys()))
    ok = abs(got - reference_ap) <= tol
    if not ok:
        print(f"  [warn] custom accumulate self-check off by "
              f"{abs(got - reference_ap):.5f} ({got:.4f} vs {reference_ap:.4f}); "
              f"intervals should be treated as indicative only")
    return ok, got


def self_check_metrics(ev, img_seq, reference_stats, tol=1e-3):
    """Check AP50-95, AP50, and AP_S against standard COCO ``summarize()`` values."""
    got = metrics_on_positions(ev, list(img_seq.keys()), BOOTSTRAP_METRICS)
    ok = True
    for metric in BOOTSTRAP_METRICS:
        ref = float(reference_stats[METRIC_STAT_INDEX[metric]])
        diff = abs(got[metric] - ref)
        metric_ok = diff <= tol
        ok = ok and metric_ok
        level = "ok" if metric_ok else "FAIL"
        print(f"  [self-check/{level}] {metric}: custom={got[metric]:.6f} "
              f"pycocotools={ref:.6f} diff={diff:.2e}")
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


def sequence_counts_from_samples(samples, img_seq, sequence_keys):
    """Convert expanded image-position samples into aligned sequence multiplicities."""
    first_image = {}
    for image_id, sequence in img_seq.items():
        first_image.setdefault(sequence, image_id)
    missing = [sequence for sequence in sequence_keys if sequence not in first_image]
    if missing:
        raise ValueError(f"sequence keys are absent from img_seq: {missing}")
    max_image_id = max(img_seq) if img_seq else -1
    counts = np.zeros((len(samples), len(sequence_keys)), dtype=np.int16)
    for sample_index, sample in enumerate(samples):
        image_counts = np.bincount(
            np.asarray(sample, dtype=np.int64), minlength=max_image_id + 1
        )
        counts[sample_index] = [
            image_counts[first_image[sequence]] for sequence in sequence_keys
        ]
    return counts


def bootstrap_metrics_from_sequence_counts(prepared, sequence_counts, batch_size=16,
                                           progress=None):
    """Evaluate many sequence-resample count vectors from pre-sorted TP/FP events.

    Repeating every detection and ground-truth item ``k`` times is equivalent to
    weighting its TP/FP and positive-ground-truth contribution by the sequence
    multiplicity ``k``. Sorting is therefore performed once per model. Exactly tied
    confidence scores can differ only through stable tie ordering; the paired entry
    point regression-checks one expanded resample to a tolerance of 1e-6 AP.
    """
    counts = np.asarray(sequence_counts, dtype=np.int16)
    if counts.ndim == 1:
        counts = counts[None, :]
    n_sample, n_sequence = counts.shape
    if n_sequence != len(prepared["sequence_keys"]):
        raise ValueError("sequence count width does not match prepared sequence keys")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    iou_thrs = prepared["iou_thrs"]
    rec_thrs = prepared["rec_thrs"]
    n_iou = len(iou_thrs)
    n_category = prepared["n_categories"]
    area_values = {
        label: np.full((n_sample, n_iou, n_category), np.nan, dtype=np.float64)
        for label in prepared["areas"]
    }

    for start in range(0, n_sample, batch_size):
        end = min(start + batch_size, n_sample)
        count_batch = counts[start:end]
        for area_label, records in prepared["areas"].items():
            target = area_values[area_label]
            for category_index, record in enumerate(records):
                positives = count_batch @ record["gt_counts"]
                valid_rows = np.flatnonzero(positives > 0)
                if not len(valid_rows):
                    continue
                det_sequence = record["det_sequence"]
                det_weights = count_batch[:, det_sequence]
                n_detection = len(det_sequence)
                for iou_index in range(n_iou):
                    tp_sum = np.cumsum(
                        record["tps"][iou_index][None, :] * det_weights,
                        axis=1, dtype=np.float64,
                    )
                    fp_sum = np.cumsum(
                        record["fps"][iou_index][None, :] * det_weights,
                        axis=1, dtype=np.float64,
                    )
                    recall = tp_sum / positives[:, None]
                    precision = tp_sum / (tp_sum + fp_sum + np.spacing(1))
                    precision = np.maximum.accumulate(
                        precision[:, ::-1], axis=1
                    )[:, ::-1]
                    for local_row in valid_rows:
                        q = np.zeros(len(rec_thrs), dtype=np.float64)
                        indices = np.searchsorted(
                            recall[local_row], rec_thrs, side="left"
                        )
                        valid = indices < n_detection
                        q[valid] = precision[local_row, indices[valid]]
                        target[start + local_row, iou_index, category_index] = q.mean()
        if progress is not None:
            progress(end, n_sample)

    out = {}
    requested = prepared["metrics"]
    if "AP50-95" in requested:
        out["AP50-95"] = np.nanmean(area_values["all"], axis=(1, 2)).tolist()
    if "AP50" in requested:
        at_50 = np.flatnonzero(
            np.isclose(iou_thrs, 0.50, rtol=0.0, atol=1e-12)
        )
        if len(at_50) != 1:
            raise ValueError("COCO evaluator does not contain exactly one IoU=0.50 threshold")
        out["AP50"] = np.nanmean(
            area_values["all"][:, int(at_50[0]), :], axis=1
        ).tolist()
    if "AP_S" in requested:
        out["AP_S"] = np.nanmean(area_values["small"], axis=(1, 2)).tolist()
    return out


def percentile_ci(vals, lo=0.025, hi=0.975):
    """Percentile interval, ignoring NaNs. Returns ``(lo, hi)``."""
    v = sorted(x for x in vals if x == x)
    if not v:
        return float("nan"), float("nan")
    n = len(v)
    return v[int(lo * n)], v[int(hi * n)]


def load_or_predict(run, images, cache_dir, runs_dir, imgsz=DEFAULT_IMGSZ,
                    max_det=300, weights_name="best.pt", scoring_max_dets=None):
    """Return cached per-image predictions for ``run``, running inference if absent.

    ``max_det`` declares the class-agnostic per-image detector cap used to create
    the cache. A cache must never be scored above that declared cap.
    """
    import json

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_f = cache_dir / f"{run}_testdev.json"
    if scoring_max_dets is not None and int(scoring_max_dets) > int(max_det):
        raise SystemExit(
            f"[{run}] requested COCOeval maxDets={scoring_max_dets}, but the "
            f"prediction cache/inference cap is declared as max_det={max_det}; "
            "generate a new higher-cap cache instead of rescoring truncated predictions"
        )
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
                        help="COCOeval per-image/category cap; main tables use 100")
    parser.add_argument("--prediction-max-det", type=int, default=300,
                        help="declared class-agnostic per-image cap used to create the "
                             "prediction cache (archived caches used for this analysis "
                             "have max_det=300)")
    parser.add_argument("--allow-nonstandard-split", action="store_true",
                        help="allow splits other than 1610 images / 61 sequences and "
                             "permit missing label files (not a manuscript run)")
    parser.add_argument("--nboot", type=int, default=DEFAULT_NBOOT,
                        help="number of bootstrap replicates")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--boot-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED,
                        help="RNG seed for the resampling scheme (shared across pairs)")
    return parser
