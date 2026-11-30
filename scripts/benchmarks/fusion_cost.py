"""CPU time of the fusion step alone (Array R1 C7 / R2.4): TMC and WBF on the 109-video pool.

Detector outputs are loaded first and excluded from timing; each method is timed end to end
(clustering + temporal step + detection export) over all pool frames, repeated --repeats times,
and reported as milliseconds per frame (median over repeats). Run with OMP_NUM_THREADS=1 (and the
OpenBLAS/MKL equivalents) for single-thread numbers; no GPU is used.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fusion_baselines  # noqa: E402
import tmc  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, default=REPO / "results/zeroshot_ovod/pool_v1")
    ap.add_argument("--sources", default="sam3-pcs-1008px-chunk7,owlv2,grounding-dino,yolo-world")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=REPO / "results/cost/fusion_cpu.csv")
    args = ap.parse_args()
    gt_d = json.loads((args.run_dir / "gt_coco.json").read_text())
    frames = tmc.frames_from_gt(gt_d)
    sizes = {im["id"]: (im["width"], im["height"]) for im in gt_d["images"]}
    sources = tmc.load_sources(args.run_dir, args.sources.split(","))
    n = len(gt_d["images"])
    jobs = {
        "consensus (per frame)": lambda: tmc.to_detections(*tmc.run_tmc(sources, None, "none")),
        "tmc": lambda: tmc.to_detections(*tmc.run_tmc(sources, frames, "none")),
        "wbf": lambda: fusion_baselines.build("wbf", sources, frames, sizes),
        "pool-nms": lambda: fusion_baselines.build("pool-nms", sources, frames, sizes),
    }
    rows = []
    for name, f in jobs.items():
        ts = []
        for _ in range(args.repeats):
            t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
        ms = 1000 * float(np.median(ts)) / n
        rows.append(f"{name},{n},{ms:.3f},{platform.processor() or platform.machine()},{tmc.git_hash()}")
        print(name, f"{ms:.3f} ms/frame", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("method,n_frames,ms_per_frame,cpu,git_hash\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
