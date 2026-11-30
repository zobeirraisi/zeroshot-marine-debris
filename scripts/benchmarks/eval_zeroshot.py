#!/usr/bin/env python3
"""COCOeval scoring for a zero-shot OVOD run (PLAN.md W4-5, Gate G3).

Reads a run directory written by run_zeroshot.py
(results/zeroshot_ovod/<run_id>/{gt_coco.json,image_conditions.json,<model>_detections.json})
and writes three tables back into it:

- overall.csv     one row per model: AP, AP50, AR100 over the whole eval core.
- per_class.csv    model x taxonomy class: AP, AP50, n_gt_instances.
- per_condition.csv model x (lighting/sea_state/viewpoint/density/underwater) value:
                     AP, AP50, n_images, n_gt_instances -- the failure-analysis table
                     (glint/wave/small-object breakdowns come from these dimensions).

Usage:
    .venv/bin/python scripts/benchmarks/eval_zeroshot.py --run-id 20260719
    .venv/bin/python scripts/benchmarks/eval_zeroshot.py --run-id 20260719 --models yolo-world owlv2
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results" / "zeroshot_ovod"

CONDITION_DIMS = ["lighting", "sea_state", "viewpoint", "density", "scene", "underwater"]


def _quiet_eval(coco_gt: COCO, coco_dt, img_ids=None, cat_ids=None) -> COCOeval | None:
    """Run COCOeval silently; return None if the subset has no GT annotations (AP undefined)."""
    # pycocotools treats imgIds=None/catIds=None as a literal id to filter on (matches
    # nothing), not "no filter" -- that requires the [] default, so translate explicitly.
    ann_ids = coco_gt.getAnnIds(imgIds=img_ids or [], catIds=cat_ids or [])
    if not ann_ids:
        return None
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    if img_ids is not None:
        ev.params.imgIds = list(img_ids)
    if cat_ids is not None:
        ev.params.catIds = list(cat_ids)
    with contextlib.redirect_stdout(io.StringIO()):
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev


def load_run(run_dir: Path):
    coco_gt = COCO(str(run_dir / "gt_coco.json"))
    image_conditions = json.load(open(run_dir / "image_conditions.json"))
    # JSON keys are strings; image ids in COCO are ints.
    image_conditions = {int(k): v for k, v in image_conditions.items()}
    return coco_gt, image_conditions


def load_dt(coco_gt: COCO, run_dir: Path, model_name: str):
    dt_path = run_dir / f"{model_name}_detections.json"
    if not dt_path.exists():
        return None, None
    dets = json.load(open(dt_path))
    if not dets:
        return [], None
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
    return dets, coco_dt


def overall_row(model_name: str, coco_gt: COCO, coco_dt, img_ids=None) -> dict:
    if coco_dt is None:
        return {"model": model_name, "AP": None, "AP50": None, "AR100": None, "n_dets": 0}
    ev = _quiet_eval(coco_gt, coco_dt, img_ids=img_ids)
    if ev is None:
        return {"model": model_name, "AP": None, "AP50": None, "AR100": None, "n_dets": len(coco_dt.anns)}
    return {
        "model": model_name,
        "AP": round(ev.stats[0], 4),
        "AP50": round(ev.stats[1], 4),
        "AR100": round(ev.stats[8], 4),
        "n_dets": len(coco_dt.anns),
    }


def per_class_rows(model_name: str, coco_gt: COCO, coco_dt, img_ids=None) -> list[dict]:
    rows = []
    for cat in coco_gt.loadCats(coco_gt.getCatIds()):
        n_gt = len(coco_gt.getAnnIds(imgIds=img_ids or [], catIds=[cat["id"]]))
        row = {"model": model_name, "class": cat["name"], "n_gt_instances": n_gt, "AP": None, "AP50": None}
        if coco_dt is not None and n_gt > 0:
            ev = _quiet_eval(coco_gt, coco_dt, img_ids=img_ids, cat_ids=[cat["id"]])
            if ev is not None:
                row["AP"] = round(ev.stats[0], 4)
                row["AP50"] = round(ev.stats[1], 4)
        rows.append(row)
    return rows


def per_condition_rows(model_name: str, coco_gt: COCO, coco_dt, image_conditions: dict) -> list[dict]:
    rows = []
    for dim in CONDITION_DIMS:
        by_value: dict = defaultdict(list)
        for img_id, cond in image_conditions.items():
            by_value[cond.get(dim)].append(img_id)
        for value, img_ids in sorted(by_value.items(), key=lambda kv: str(kv[0])):
            if value is None:
                continue
            n_gt = len(coco_gt.getAnnIds(imgIds=img_ids))
            row = {
                "model": model_name, "condition_dim": dim, "value": value,
                "n_images": len(img_ids), "n_gt_instances": n_gt, "AP": None, "AP50": None,
            }
            if coco_dt is not None and n_gt > 0:
                ev = _quiet_eval(coco_gt, coco_dt, img_ids=img_ids)
                if ev is not None:
                    row["AP"] = round(ev.stats[0], 4)
                    row["AP50"] = round(ev.stats[1], 4)
            rows.append(row)
    return rows


def _upsert_csv(path: Path, new_df: pd.DataFrame, key_col: str = "model") -> pd.DataFrame:
    """Merge new_df into path's existing CSV, replacing any rows whose key_col matches
    a model just (re-)scored and leaving every other model's rows untouched. A plain
    overwrite here would silently delete other models' results any time --models scopes
    a run to a subset -- exactly what happened when a yolo-world-only invocation wiped
    the grounding-dino/owlv2/sam3-pcs rows out of these CSVs."""
    if new_df.empty:
        return new_df
    if path.exists():
        existing = pd.read_csv(path)
        existing = existing[~existing[key_col].isin(new_df[key_col].unique())]
        merged = pd.concat([existing, new_df], ignore_index=True)
    else:
        merged = new_df
    merged = merged.sort_values(key_col).reset_index(drop=True)
    merged.to_csv(path, index=False)
    return merged


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--models", nargs="+", default=None, help="default: all *_detections.json in the run dir")
    ap.add_argument("--subset", choices=["all", "surface", "underwater"], default="all",
                     help="restrict scoring to a viewpoint subset. 'surface' is the primary benchmark "
                          "for the stated water-surface application; 'all' keeps the mixed-viewpoint "
                          "numbers. Non-'all' subsets write to <subset>_*.csv so they never overwrite "
                          "the full-core tables.")
    args = ap.parse_args()

    run_dir = RESULTS / args.run_id
    coco_gt, image_conditions = load_run(run_dir)

    if args.subset == "all":
        img_ids = None
        prefix = ""
    else:
        want_uw = args.subset == "underwater"
        img_ids = sorted(i for i, c in image_conditions.items() if bool(c["underwater"]) == want_uw)
        image_conditions = {i: c for i, c in image_conditions.items() if i in set(img_ids)}
        prefix = f"{args.subset}_"
        n_videos = len({c["video"] for c in image_conditions.values()})
        print(f"subset={args.subset}: {n_videos} videos, {len(img_ids)} images")

    models = args.models or sorted(p.stem.replace("_detections", "") for p in run_dir.glob("*_detections.json"))
    if not models:
        raise SystemExit(f"no *_detections.json found in {run_dir}")

    overall, per_class, per_condition = [], [], []
    for model_name in models:
        print(f"scoring {model_name}...")
        dets, coco_dt = load_dt(coco_gt, run_dir, model_name)
        if dets is None:
            print(f"  SKIP: no detections file for {model_name}")
            continue
        overall.append(overall_row(model_name, coco_gt, coco_dt, img_ids))
        per_class += per_class_rows(model_name, coco_gt, coco_dt, img_ids)
        per_condition += per_condition_rows(model_name, coco_gt, coco_dt, image_conditions)

    overall_df = _upsert_csv(run_dir / f"{prefix}overall.csv", pd.DataFrame(overall))
    per_class_df = _upsert_csv(run_dir / f"{prefix}per_class.csv", pd.DataFrame(per_class))
    per_condition_df = _upsert_csv(run_dir / f"{prefix}per_condition.csv", pd.DataFrame(per_condition))

    print(f"\n=== overall ({run_dir / (prefix + 'overall.csv')}) ===")
    print(overall_df.to_string(index=False))
    print(f"\nwrote per_class.csv ({len(per_class_df)} rows), "
          f"per_condition.csv ({len(per_condition_df)} rows) -> {run_dir}")


if __name__ == "__main__":
    main()
