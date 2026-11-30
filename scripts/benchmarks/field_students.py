#!/usr/bin/env python3
"""Chabahar field test: RT-DETR-L students on the field inference frames (FIELD_ANALYSIS_PLAN.md).

The ten students of the 5-labeled-video pilot (`student_pilot.py`): folds 0-4, supervised only
(``_sup``) and supervised + committee pseudo-labels (``_sup_tmc``), seed 0, ``last.pt`` (no
selection on any test data), 640 px, conf 0.001 -- the same inference call as the pilot. Each
writes ``<run-dir>/student-f<k>-<sup|sup_tmc>_detections.json`` next to the zero-shot runs, and
the per-frame time goes to the log (model load excluded).

Usage (repo root, an RTX 3090 machine or the 4090):
    .venv/bin/python scripts/benchmarks/field_students.py --run-dir results/zeroshot_ovod/field_v1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import REPO_ROOT, load_field_core
from run_detection_infer import infer_ultralytics

STUDENTS = REPO_ROOT / "results" / "student"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "results/zeroshot_ovod/field_v1")
    ap.add_argument("--subset", default="infer", choices=["infer", "labeled", "clean", "all"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    a = ap.parse_args()
    paths = load_field_core(subset=a.subset)["video_frame_paths"]
    a.run_dir.mkdir(parents=True, exist_ok=True)
    timing = {}
    for f in range(5):
        for kind in ("sup", "sup_tmc"):
            w = STUDENTS / f"pilot_f{f}_b5_canon4" / f"pilot_f{f}_b5_canon4_{kind}" / "weights" / "last.pt"
            out = a.run_dir / f"student-f{f}-{kind}_detections.json"
            if out.exists():
                print(f"skip {out.name}")
                continue
            t0 = time.time()
            dets = infer_ultralytics(str(w), paths, imgsz=a.imgsz, conf=a.conf)
            dt = (time.time() - t0) / len(paths)
            out.write_text(json.dumps(dets))
            timing[out.name] = round(dt, 4)
            print(f"{out.name}: {len(dets)} dets, {dt:.4f} s/frame (incl. JPEG decode)", flush=True)
    (a.run_dir / "students_config.json").write_text(json.dumps(
        {"weights": "results/student/pilot_f{0-4}_b5_canon4/*_{sup,sup_tmc}/weights/last.pt", "imgsz": a.imgsz,
         "conf": a.conf, "subset": a.subset, "n_frames": len(paths), "sec_per_frame": timing}, indent=1))


if __name__ == "__main__":
    main()
