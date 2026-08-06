"""Train one matched-seed VisDrone configuration from the manuscript."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import wbr_yolo  # noqa: E402,F401  Registers WBR before YAML parsing.
from ultralytics import YOLO  # noqa: E402


MODEL_CONFIGS = {
    "baseline": None,
    "p2": ROOT / "configs" / "models" / "yolo11m-p2.yaml",
    "wbr": ROOT / "configs" / "models" / "yolo11m-p2-wbr.yaml",
    "wbr-no-band": ROOT / "configs" / "models" / "yolo11m-p2-wbr-no-band.yaml",
    "wbr-no-freq": ROOT / "configs" / "models" / "yolo11m-p2-wbr-no-freq.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_CONFIGS, required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2, 42), required=True)
    parser.add_argument("--data", default="VisDrone.yaml")
    parser.add_argument("--weights", default="yolo11m.pt")
    parser.add_argument("--project", default=str(ROOT / "runs"))
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = MODEL_CONFIGS[args.model]
    if config is None:
        model = YOLO(args.weights)
    else:
        model = YOLO(str(config)).load(args.weights)

    model.train(
        data=args.data,
        epochs=150,
        patience=50,
        batch=2,
        imgsz=1280,
        cache="disk",
        device=args.device,
        workers=8,
        project=args.project,
        name=f"{args.model}-s{args.seed}",
        exist_ok=False,
        optimizer="SGD",
        seed=args.seed,
        deterministic=True,
        cos_lr=True,
        close_mosaic=15,
        amp=True,
        multi_scale=0.0,
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.3,
        val=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
