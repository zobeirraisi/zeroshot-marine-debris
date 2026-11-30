#!/usr/bin/env python3
"""Lay out the extracted Zenodo record (doi:10.5281/zenodo.23533543) in the folders the scripts expect.

    python setup_from_zenodo.py /path/to/zenodo_extracted [--runs pool,original_run,field,external] [--only m1,m2]

Writes, relative to this repository:
  data/metadata/{eval_core.json, taxonomy.json, video_catalog.csv}
  data/field_chabahar/{field_gt_coco.json, field_images.json}, data/metadata/field_sessions_chabahar.csv
  results/zeroshot_ovod/pool_v1/        ground truth + detections of the 109-video pool run (90 released videos)
  results/zeroshot_ovod/20260718/       the development-core run (Supplementary S1-S5)
  results/zeroshot_ovod/{iwhr_v1,flow_v1}/  detections only; build their ground truth from the original datasets
                                        with scripts/benchmarks/iwhr_img.py and flow_img.py
  results/zeroshot_ovod/{field_v1,field_clean_v1}/  field detections
"""
from __future__ import annotations

import argparse
import csv
import gzip
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent
RUN_DIRS = {"pool": ("detections/pool", "pool_v1"), "original_run": ("detections/original_run", "20260718"),
            "iwhr": ("detections/iwhr", "iwhr_v1"), "flow": ("detections/flow", "flow_v1"),
            "field": ("field/detections/field_v1", "field_v1"),
            "field_clean": ("field/detections/field_clean_v1", "field_clean_v1")}
GROUPS = {"pool": ["pool"], "original_run": ["original_run"], "external": ["iwhr", "flow"],
          "field": ["field", "field_clean"]}


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def gunzip(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", type=Path, help="folder with the extracted Zenodo zip files")
    ap.add_argument("--runs", default="pool,original_run,field,external")
    ap.add_argument("--only", default="", help="comma-separated detector names to unpack (default: all)")
    a = ap.parse_args()
    z = a.release
    if not (z / "annotations" / "pool_gt_coco.json").exists():
        raise SystemExit(f"{z} does not look like the extracted record (annotations/pool_gt_coco.json missing)")
    only = {m for m in a.only.split(",") if m}
    meta = REPO / "data" / "metadata"

    # metadata: development core, taxonomy, and a video catalog built from the source manifest
    copy(z / "annotations" / "eval_core.json", meta / "eval_core.json")
    copy(z / "annotations" / "taxonomy.json", meta / "taxonomy.json")
    with open(z / "annotations" / "source_manifest.csv") as fi, open(meta / "video_catalog.csv", "w", newline="") as fo:
        rows = list(csv.DictReader(fi))
        for r in rows:
            r["filename"] = r.pop("clip")
        w = csv.DictWriter(fo, fieldnames=["filename"] + [k for k in rows[0] if k != "filename"])
        w.writeheader()
        w.writerows(rows)

    # field labels and manifest
    f = z / "field"
    if (f / "annotations" / "field_gt_coco.json").exists():
        copy(f / "annotations" / "field_gt_coco.json", REPO / "data/field_chabahar/field_gt_coco.json")
        copy(f / "metadata" / "field_images.json", REPO / "data/field_chabahar/field_images.json")
        copy(f / "metadata" / "field_sessions_chabahar.csv", meta / "field_sessions_chabahar.csv")

    # detection runs
    runs = [r for g in a.runs.split(",") for r in GROUPS.get(g, [g])]
    for run in runs:
        src_rel, dst_name = RUN_DIRS[run]
        src, dst = z / src_rel, REPO / "results" / "zeroshot_ovod" / dst_name
        if not src.exists():
            print(f"skip {run}: {src} not found")
            continue
        n = 0
        for p in sorted(src.glob("*_detections.json.gz")):
            if only and p.name.removesuffix("_detections.json.gz") not in only:
                continue
            gunzip(p, dst / p.name.removesuffix(".gz"))
            n += 1
        for p in sorted((src / "configs").glob("*")) if (src / "configs").exists() else []:
            copy(p, dst / p.name)
        for p in sorted(src.glob("*.json")) + sorted(src.glob("*.yaml")):  # field runs keep configs beside dets
            copy(p, dst / p.name)
        if run == "pool":
            copy(z / "annotations" / "pool_gt_coco.json", dst / "gt_coco.json")
            copy(z / "annotations" / "pool_image_conditions.json", dst / "image_conditions.json")
        elif run == "original_run":
            copy(z / "annotations" / "original_run_gt_coco.json", dst / "gt_coco.json")
            copy(z / "annotations" / "original_run_image_conditions.json", dst / "image_conditions.json")
        print(f"{run}: {n} detection files -> {dst.relative_to(REPO)}")


if __name__ == "__main__":
    main()
