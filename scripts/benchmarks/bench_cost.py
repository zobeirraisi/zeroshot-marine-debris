"""Compute-cost benchmark for paper A (Array R1, R2.4 / R1.5): one detector per call, one GPU.

Measures, on the same evenly spaced pool frames for every model (the same sampling as
run_zeroshot.py --limit, so every source resolution is represented):
  * seconds per frame (CUDA-synchronized wall time, model load and warm-up excluded),
  * peak GPU memory allocated / reserved by PyTorch during the timed loop,
  * parameter count of the largest torch module the wrapper holds,
  * model load time.
Run each model in its own process so peak-memory counters are clean, e.g.

  for m in yolo-world grounding-dino owlv2 sam3-pcs:728 sam3-pcs:1008 student; do
      .venv/bin/python scripts/benchmarks/bench_cost.py --model $m --out results/cost/bench.csv
  done

`sam3-pcs:<imgsz>` sets the SAM3 input size (1008 issues the 13 prompts in two calls, as in
the paper's runs). `student` is the RT-DETR-L student (ultralytics, 640 px).
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import class_prompts, load_eval_core  # noqa: E402
from models import build_detector  # noqa: E402

import subprocess


def git_hash() -> str:
    if os.environ.get("BENCH_GIT_HASH"):  # set by the caller when the run host has a stale checkout
        return os.environ["BENCH_GIT_HASH"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parent).strip()
    except Exception:
        return "unknown"


DEFAULT_STUDENT = "results/student/pilot_f0_b5_canon4/pilot_f0_b5_canon4_sup_tmc/weights/last.pt"


def largest_module_params(obj, depth: int = 4, seen: set | None = None) -> int:
    """Parameter count of the largest nn.Module reachable from a wrapper object."""
    seen = seen if seen is not None else set()
    if id(obj) in seen or depth < 0:
        return 0
    seen.add(id(obj))
    if isinstance(obj, torch.nn.Module):
        return sum(p.numel() for p in obj.parameters())
    best = 0
    for v in getattr(obj, "__dict__", {}).values():
        if isinstance(v, (str, bytes, int, float, np.ndarray)):
            continue
        best = max(best, largest_module_params(v, depth - 1, seen))
    return best


class Student:
    """RT-DETR-L student wrapper with the Detector.detect interface."""

    def __init__(self, weights: str, device: str, imgsz: int = 640, conf: float = 0.001):
        from ultralytics import RTDETR
        self.model, self.device, self.imgsz, self.conf = RTDETR(weights), device, imgsz, conf

    def detect(self, image_bgr, prompts):
        r = self.model.predict(image_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        return [{"bbox": b} for b in r.boxes.xywh.cpu().numpy().tolist()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="detector name, sam3-pcs:<imgsz>, or student")
    ap.add_argument("--n-frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--device", default="0")
    ap.add_argument("--student-weights", default=DEFAULT_STUDENT)
    ap.add_argument("--weights", default=None, help="HF checkpoint for larger variants (e.g. owlv2-large)")
    ap.add_argument("--label", default=None, help="row label (default: --model)")
    ap.add_argument("--max-prompts-per-call", type=int, default=None,
                    help="SAM3 only; default: 7 at imgsz >= 896 (two calls, as in the paper), else one call")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gt = load_eval_core(core="pool")
    images = gt["coco"]["images"]
    images = images[::max(len(images) // args.n_frames, 1)][:args.n_frames]
    frames = [cv2.imread(str(gt["video_frame_paths"][im["id"]])) for im in images]
    prompts = class_prompts()
    dev = int(args.device) if args.device.isdigit() else args.device

    t_load = time.perf_counter()
    name, imgsz = args.model, None
    if name == "student":
        det = Student(args.student_weights, args.device)
    else:
        kw = {"conf": 0.1, "device": dev}
        if args.weights:
            kw["weights"] = args.weights
        if name.startswith("sam3-pcs"):
            name, _, s = name.partition(":")
            imgsz = int(s or 728)
            kw["imgsz"] = imgsz
            mpc = args.max_prompts_per_call or (7 if imgsz >= 896 else None)
            if mpc:
                kw["max_prompts_per_call"] = mpc
        det = build_detector(name, **kw)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load

    for f in frames[:args.warmup]:
        det.detect(f, prompts)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for f in frames:
        t0 = time.perf_counter()
        det.detect(f, prompts)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    t = np.array(times)
    row = {
        "model": args.label or args.model, "imgsz": imgsz or "", "n_frames": len(frames),
        "s_per_frame_mean": round(float(t.mean()), 4), "s_per_frame_median": round(float(np.median(t)), 4),
        "s_per_frame_p95": round(float(np.percentile(t, 95)), 4), "fps": round(float(1 / t.mean()), 2),
        "peak_mem_alloc_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peak_mem_reserved_GB": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        "params_M": round(largest_module_params(det) / 1e6, 1), "load_s": round(load_s, 1),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "host": platform.node(),
        "git_hash": git_hash(),
    }
    print(row, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new = not args.out.exists()
    with open(args.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
