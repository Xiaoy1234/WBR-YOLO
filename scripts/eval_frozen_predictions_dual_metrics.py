r"""Isolate metric-code effects using one frozen set of VisDrone predictions.

This entry point does not train a model and does not run inference.  It feeds the
same cached, post-NMS detections to two metric implementations:

1. COCOeval from ``pycocotools``; and
2. the matching and AP integration code shipped with the installed Ultralytics.

Keeping boxes, scores, classes, image order, ground truth, and the per-image
detection cap fixed isolates the residual difference attributable to metric code.
It must not be interpreted as a comparison of complete validation workflows.

Example
-------
::

    python scripts/eval_frozen_predictions_dual_metrics.py \
        --images /data/VisDrone/images/test \
        --cache /data/preds_cache \
        --run V01_baseline_s42 \
        --max-dets 300 \
        --out results/frozen_dual_metrics
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import ultralytics
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import DetMetrics, box_iou

import seq_bootstrap as S


DEFAULT_RUNS = ["V01_baseline_s42"]
DEFAULT_SHARED_MAX_DETS = 300
SCRIPT_VERSION = "2026-08-11.shared-cap-full-stats-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--images", required=True, help="VisDrone test-dev image directory"
    )
    parser.add_argument(
        "--cache", required=True, help="directory containing <run>_testdev.json"
    )
    parser.add_argument(
        "--run",
        action="append",
        dest="runs",
        help="run identifier; repeat for multiple caches (default: V01_baseline_s42)",
    )
    parser.add_argument(
        "--reuse-csv",
        help="optional prior CSV whose Ultralytics AP50/AP50-95 values are reused "
             "after exact run, max-dets, and cache-SHA checks; pycocotools metrics "
             "are always recomputed with the current generalized accumulator",
    )
    parser.add_argument(
        "--max-dets",
        type=int,
        default=DEFAULT_SHARED_MAX_DETS,
        help="shared class-agnostic top-N per image applied once before both "
             "implementations; COCOeval receives the same numeric cap "
             "(default: 300)",
    )
    parser.add_argument(
        "--prediction-max-det",
        type=int,
        default=300,
        help="declared class-agnostic per-image cap used to create the cache",
    )
    parser.add_argument(
        "--out", default="results/frozen_dual_metrics", help="output directory"
    )
    parser.add_argument(
        "--expected-images",
        type=int,
        default=1610,
        help="fail unless this many images and label files are present; use 0 to disable",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(images: list[str], expected_images: int) -> None:
    if expected_images and len(images) != expected_images:
        raise SystemExit(
            f"expected {expected_images} images, found {len(images)}; "
            "check the VisDrone test-dev split"
        )
    missing = []
    for image in images:
        label = Path(image.replace("/images/", "/labels/")).with_suffix(".txt")
        if not label.exists():
            missing.append(str(label))
    if missing:
        preview = "\n".join(missing[:5])
        raise SystemExit(
            f"missing {len(missing)} label files; first missing paths:\n{preview}"
        )


def xywh_to_xyxy(rows: list[list[float]]) -> np.ndarray:
    if not rows:
        return np.empty((0, 4), dtype=np.float32)
    arr = np.asarray(rows, dtype=np.float32)
    out = arr.copy()
    out[:, 2] = arr[:, 0] + arr[:, 2]
    out[:, 3] = arr[:, 1] + arr[:, 3]
    return out


def limit_predictions(preds: list[dict], max_dets: int) -> list[dict]:
    """Apply one shared class-agnostic top-N cap independently to every image."""
    by_image: dict[int, list[dict]] = defaultdict(list)
    for pred in preds:
        by_image[int(pred["image_id"])].append(pred)
    limited = []
    for image_id in sorted(by_image):
        ranked = sorted(
            by_image[image_id],
            key=lambda item: float(item["score"]),
            reverse=True,
        )
        limited.extend(ranked[:max_dets])
    return limited


def ultralytics_metrics(
    gt_dict: dict, preds: list[dict]
) -> tuple[dict[str, float], int]:
    """Score cached detections with the installed Ultralytics metric code."""
    gt_by_image: dict[int, list[dict]] = defaultdict(list)
    pred_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in gt_dict["annotations"]:
        gt_by_image[int(ann["image_id"])].append(ann)
    for pred in preds:
        pred_by_image[int(pred["image_id"])].append(pred)

    names = {i: name for i, name in enumerate(S.VISDRONE_NAMES)}
    metrics = DetMetrics(names=names)
    matcher = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    n_scored = 0

    for image in gt_dict["images"]:
        image_id = int(image["id"])
        ground_truth = gt_by_image.get(image_id, [])
        detections = sorted(
            pred_by_image.get(image_id, []),
            key=lambda item: float(item["score"]),
            reverse=True,
        )
        n_scored += len(detections)

        gt_cls_np = np.asarray(
            [int(item["category_id"]) - 1 for item in ground_truth], dtype=np.float32
        )
        pred_cls_np = np.asarray(
            [int(item["category_id"]) - 1 for item in detections], dtype=np.float32
        )
        conf_np = np.asarray(
            [float(item["score"]) for item in detections], dtype=np.float32
        )
        gt_boxes = torch.from_numpy(
            xywh_to_xyxy([item["bbox"] for item in ground_truth])
        )
        pred_boxes = torch.from_numpy(
            xywh_to_xyxy([item["bbox"] for item in detections])
        )
        gt_cls = torch.from_numpy(gt_cls_np)
        pred_cls = torch.from_numpy(pred_cls_np)

        if len(ground_truth) == 0 or len(detections) == 0:
            correct = np.zeros((len(detections), 10), dtype=bool)
        else:
            iou = box_iou(gt_boxes, pred_boxes)
            correct = DetectionValidator.match_predictions(
                matcher, pred_cls, gt_cls, iou
            ).cpu().numpy()

        # This mirrors DetectionValidator.update_metrics in Ultralytics 8.4.37.
        metrics.update_stats(
            {
                "tp": correct,
                "conf": conf_np,
                "pred_cls": pred_cls_np,
                "target_cls": gt_cls_np,
                "target_img": np.unique(gt_cls_np),
            }
        )

    metrics.process(plot=False)
    result = metrics.results_dict
    return {
        "AP50": float(result["metrics/mAP50(B)"]),
        "AP50-95": float(result["metrics/mAP50-95(B)"]),
    }, n_scored


def evaluate_one(
    run: str, cache_dir: Path, gt_dict: dict, max_dets: int
) -> dict[str, object]:
    cache_file = cache_dir / f"{run}_testdev.json"
    if not cache_file.exists():
        raise SystemExit(f"prediction cache not found: {cache_file}")
    raw_preds = json.loads(cache_file.read_text(encoding="utf-8"))
    preds = limit_predictions(raw_preds, max_dets)

    coco_eval = S.make_eval(gt_dict, preds, max_dets=max_dets)
    coco_stats = S.full_stats(coco_eval)
    ultra, n_scored = ultralytics_metrics(gt_dict, preds)

    return {
        "run": run,
        "max_dets": max_dets,
        "n_images": len(gt_dict["images"]),
        "n_ground_truth": len(gt_dict["annotations"]),
        "n_predictions_raw": len(raw_preds),
        "n_predictions_shared": len(preds),
        "n_predictions_scored": n_scored,
        "pycocotools_AP50": float(coco_stats[1]),
        "ultralytics_AP50": ultra["AP50"],
        "delta_ultralytics_minus_pycocotools_AP50": ultra["AP50"]
        - float(coco_stats[1]),
        "pycocotools_AP50-95": float(coco_stats[0]),
        "ultralytics_AP50-95": ultra["AP50-95"],
        "delta_ultralytics_minus_pycocotools_AP50-95": ultra["AP50-95"]
        - float(coco_stats[0]),
        "cache_sha256": sha256_file(cache_file),
    }


def read_reuse_rows(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Read a prior result table while preserving its run order."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"reuse CSV is empty: {path}")
    required = {
        "run", "max_dets", "ultralytics_AP50", "ultralytics_AP50-95",
        "cache_sha256",
    }
    missing = required.difference(rows[0])
    if missing:
        raise SystemExit(
            f"reuse CSV lacks required columns {sorted(missing)}: {path}"
        )
    order, indexed = [], {}
    for row in rows:
        run = row["run"]
        if run in indexed:
            raise SystemExit(f"duplicate run in reuse CSV: {run}")
        order.append(run)
        indexed[run] = row
    return order, indexed


def evaluate_one_reusing_ultralytics(
    run: str,
    cache_dir: Path,
    gt_dict: dict,
    max_dets: int,
    source: dict[str, str],
) -> dict[str, object]:
    """Recompute COCO metrics but reuse a verified prior Ultralytics endpoint."""
    if int(source["max_dets"]) != max_dets:
        raise SystemExit(
            f"reuse row for {run} has max_dets={source['max_dets']}, "
            f"requested {max_dets}"
        )
    cache_file = cache_dir / f"{run}_testdev.json"
    if not cache_file.exists():
        raise SystemExit(f"prediction cache not found: {cache_file}")
    cache_sha = sha256_file(cache_file)
    if cache_sha != source["cache_sha256"]:
        raise SystemExit(
            f"cache SHA mismatch for {run}; refusing to reuse Ultralytics values"
        )

    raw_preds = json.loads(cache_file.read_text(encoding="utf-8"))
    preds = limit_predictions(raw_preds, max_dets)
    coco_eval = S.make_eval(gt_dict, preds, max_dets=max_dets)
    coco_stats = S.full_stats(coco_eval)
    ultra_ap50 = float(source["ultralytics_AP50"])
    ultra_ap = float(source["ultralytics_AP50-95"])

    for key, actual in (
        ("n_images", len(gt_dict["images"])),
        ("n_ground_truth", len(gt_dict["annotations"])),
        ("n_predictions_raw", len(raw_preds)),
    ):
        if source.get(key) not in (None, "") and int(source[key]) != actual:
            raise SystemExit(
                f"reuse row mismatch for {run}: {key}={source[key]}, current={actual}"
            )

    return {
        "run": run,
        "max_dets": max_dets,
        "n_images": len(gt_dict["images"]),
        "n_ground_truth": len(gt_dict["annotations"]),
        "n_predictions_raw": len(raw_preds),
        "n_predictions_shared": len(preds),
        "n_predictions_scored": len(preds),
        "pycocotools_AP50": float(coco_stats[1]),
        "ultralytics_AP50": ultra_ap50,
        "delta_ultralytics_minus_pycocotools_AP50": ultra_ap50 - float(coco_stats[1]),
        "pycocotools_AP50-95": float(coco_stats[0]),
        "ultralytics_AP50-95": ultra_ap,
        "delta_ultralytics_minus_pycocotools_AP50-95": ultra_ap - float(coco_stats[0]),
        "cache_sha256": cache_sha,
    }


def validate_output_rows(rows: list[dict[str, object]]) -> None:
    """Reject stale summarize() sentinels and non-finite metric output."""
    metric_fields = (
        "pycocotools_AP50", "ultralytics_AP50",
        "delta_ultralytics_minus_pycocotools_AP50",
        "pycocotools_AP50-95", "ultralytics_AP50-95",
        "delta_ultralytics_minus_pycocotools_AP50-95",
    )
    for row in rows:
        for field in metric_fields:
            value = float(row[field])
            if not math.isfinite(value) or value == -1.0:
                raise SystemExit(
                    f"invalid metric output for {row['run']}: {field}={value}"
                )


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def main() -> None:
    args = parse_args()
    if args.max_dets <= 0:
        raise SystemExit("--max-dets must be positive")
    if args.max_dets > args.prediction_max_det:
        raise SystemExit(
            f"--max-dets={args.max_dets} exceeds the declared cache "
            f"--prediction-max-det={args.prediction_max_det}; use a higher-cap cache"
        )

    images = S.list_images(args.images)
    validate_dataset(images, args.expected_images)
    gt_dict, img_seq = S.build_gt(images, strict_labels=bool(args.expected_images))
    S.validate_visdrone_testdev(
        images, img_seq, strict=bool(args.expected_images)
    )
    cache_dir = Path(args.cache)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    reuse_path = Path(args.reuse_csv) if args.reuse_csv else None
    reuse_order, reuse_rows = ([], {})
    if reuse_path:
        if not reuse_path.exists():
            raise SystemExit(f"reuse CSV not found: {reuse_path}")
        reuse_order, reuse_rows = read_reuse_rows(reuse_path)
    runs = args.runs or (reuse_order if reuse_path else list(DEFAULT_RUNS))

    rows = []
    for run in runs:
        if reuse_path:
            if run not in reuse_rows:
                raise SystemExit(f"run absent from reuse CSV: {run}")
            row = evaluate_one_reusing_ultralytics(
                run, cache_dir, gt_dict, args.max_dets, reuse_rows[run]
            )
        else:
            row = evaluate_one(run, cache_dir, gt_dict, args.max_dets)
        rows.append(row)
        print(
            f"[{run}] AP50-95 pycocotools={row['pycocotools_AP50-95']:.6f} "
            f"Ultralytics={row['ultralytics_AP50-95']:.6f} "
            f"delta={100 * row['delta_ultralytics_minus_pycocotools_AP50-95']:+.3f} pp"
        )
        print(
            f"[{run}] AP50    pycocotools={row['pycocotools_AP50']:.6f} "
            f"Ultralytics={row['ultralytics_AP50']:.6f} "
            f"delta={100 * row['delta_ultralytics_minus_pycocotools_AP50']:+.3f} pp"
        )

    validate_output_rows(rows)
    csv_path = out_dir / f"frozen_dual_metrics_maxdets{args.max_dets}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    audit = {
        "script_version": SCRIPT_VERSION,
        "analysis": (
            "same frozen predictions and one shared class-agnostic per-image "
            "prefilter through two metric implementations"
        ),
        "interpretation": (
            "The reported delta isolates metric-code effects after predictions and "
            "one shared class-agnostic per-image top-N cap have been held fixed. "
            "COCOeval maxDets is per image-category with useCats=1 and is non-binding "
            "after the shared prefilter at the same numeric N."
        ),
        "images": str(Path(args.images).resolve()),
        "cache_directory": str(cache_dir.resolve()),
        "max_dets": args.max_dets,
        "prediction_max_det": args.prediction_max_det,
        "shared_prefilter": {
            "scope": "per image across all categories",
            "ranking": "descending confidence",
            "top_n": args.max_dets,
            "applied_once_before_both_metrics": True,
        },
        "n_images": len(images),
        "n_ground_truth": len(gt_dict["annotations"]),
        "runs": runs,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "pycocotools": package_version("pycocotools"),
        },
        "output_csv": csv_path.name,
    }
    if reuse_path:
        audit["reuse"] = {
            "source_csv": str(reuse_path.resolve()),
            "source_csv_sha256": sha256_file(reuse_path),
            "reused_fields": ["ultralytics_AP50", "ultralytics_AP50-95"],
            "recomputed_fields": [
                "pycocotools_AP50", "pycocotools_AP50-95",
                "delta_ultralytics_minus_pycocotools_AP50",
                "delta_ultralytics_minus_pycocotools_AP50-95",
                "cache_sha256", "prediction counts",
            ],
            "guardrails": [
                "run identity", "max_dets equality", "cache SHA-256 equality",
                "dataset and prediction-count equality when present",
                "finite output with no -1 summarize sentinel",
            ],
        }
    audit_path = out_dir / f"frozen_dual_metrics_maxdets{args.max_dets}_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[write] {csv_path}")
    print(f"[write] {audit_path}")


if __name__ == "__main__":
    main()
