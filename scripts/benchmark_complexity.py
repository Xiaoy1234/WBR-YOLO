r"""Reproduce the archived params/GFLOPs/FPS checkpoint benchmark.

The canonical timing protocol is a batch-one zero tensor at 1280 x 1280,
FP16 on CUDA, eight warm-up forwards, and 40 timed model forwards with CUDA
synchronization immediately before and after timing. The FPS excludes image I/O,
preprocessing, decoding, NMS, and metric computation. GFLOPs come from the
Ultralytics ``model.info`` path (backed by thop where available).

No dataset images are read and no training is performed. By default, recomputed
values are written beside (not over) the archived ``complexity_gflops.csv`` table
so hardware-specific results can be compared explicitly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", default="runs", help="directory containing <run>/weights/best.pt"
    )
    parser.add_argument(
        "--run", action="append", dest="runs_selected",
        help="exact run identifier; repeat to select runs (default: every *_s42)",
    )
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument(
        "--device", default="cuda:0",
        help="torch device; canonical manuscript FPS uses CUDA FP16",
    )
    parser.add_argument("--weights-name", default="best.pt")
    parser.add_argument(
        "--out", default="results/complexity_gflops_recomputed.csv",
        help="output CSV (default: results/complexity_gflops_recomputed.csv)",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def selected_run_dirs(runs_dir: Path, selected: list[str] | None) -> list[Path]:
    if selected:
        dirs = [runs_dir / run for run in selected]
    else:
        dirs = sorted(path for path in runs_dir.glob("*_s42") if path.is_dir())
    if not dirs:
        raise SystemExit(f"no selected run directories under {runs_dir}")
    return dirs


def main() -> None:
    args = parse_args()
    if args.imgsz <= 0 or args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("imgsz and iterations must be positive; warmup must be non-negative")

    import torch
    import ultralytics

    import wbr_yolo  # noqa: F401 -- register custom modules before checkpoint loading
    from ultralytics import YOLO

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA device requested ({device}) but CUDA is unavailable; "
            "the canonical FPS protocol must not be replaced silently by CPU timing"
        )
    use_half = device.type == "cuda"
    if not use_half:
        print("[warn] non-CUDA timing uses FP32 and is not the canonical manuscript FPS")

    runs_dir = Path(args.runs)
    rows = []
    run_audit = []
    for run_dir in selected_run_dirs(runs_dir, args.runs_selected):
        weights = run_dir / "weights" / args.weights_name
        if not weights.exists():
            raise SystemExit(f"checkpoint not found: {weights}")

        wrapper = YOLO(str(weights))
        wrapper.model.eval()
        info = wrapper.model.info(imgsz=args.imgsz, verbose=False)
        n_params = int(info[1]) if info else sum(
            parameter.numel() for parameter in wrapper.model.parameters()
        )
        gflops = float(info[3]) if info else float("nan")

        model = wrapper.model.to(device)
        model = model.half() if use_half else model.float()
        first_parameter = next(model.parameters())
        inputs = torch.zeros(
            1, 3, args.imgsz, args.imgsz,
            device=first_parameter.device, dtype=first_parameter.dtype,
        )
        with torch.inference_mode():
            for _ in range(args.warmup):
                model(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(args.iterations):
                model(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start

        fps = args.iterations / elapsed
        base = run_dir.name.rsplit("_s", 1)[0]
        rows.append({
            "base": base,
            "params_M": f"{n_params / 1e6:.3f}",
            f"GFLOPs_{args.imgsz}px": f"{gflops:.3f}",
            f"FPS_{args.imgsz}px_b1": f"{fps:.2f}",
        })
        run_audit.append({
            "run": run_dir.name,
            "base": base,
            "weights": str(weights.resolve()),
            "weights_sha256": sha256_file(weights),
            "params": n_params,
            "gflops": gflops,
            "elapsed_seconds": elapsed,
            "fps": fps,
        })
        print(
            f"[{run_dir.name}] params={n_params / 1e6:.3f}M "
            f"GFLOPs={gflops:.3f} FPS={fps:.2f}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    audit = {
        "protocol": {
            "imgsz": args.imgsz,
            "batch": 1,
            "input": "zero tensor",
            "device": str(device),
            "precision": "FP16" if use_half else "FP32",
            "warmup_forwards": args.warmup,
            "timed_forwards": args.iterations,
            "synchronize_immediately_before_and_after": device.type == "cuda",
            "timed_scope": "model forward only",
            "excluded": ["image I/O", "preprocessing", "decoding", "NMS", "metrics"],
            "canonical_manuscript_protocol": (
                device.type == "cuda" and use_half and args.imgsz == 1280
                and args.warmup == 8 and args.iterations == 40
            ),
        },
        "complexity": {
            "source": "Ultralytics model.info",
            "thop_version": package_version("thop"),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
        },
        "runs_directory": str(runs_dir.resolve()),
        "runs": run_audit,
        "output_csv": out.name,
    }
    audit_path = out.with_name(f"{out.stem}_audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[write] {out}")
    print(f"[write] {audit_path}")


if __name__ == "__main__":
    main()
