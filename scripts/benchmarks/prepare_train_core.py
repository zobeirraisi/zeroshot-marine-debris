"""Merge all verified (CVAT-exported) train-split videos into one COCO GT.

Mirrors common.py's load_eval_core() but sources from data/metadata/splits.json's
train split instead of eval_core.json, and includes every train-split video that has
a <stem>_cvat.xml (human-verified), not just the dense_core.json picks -- dense_core
is the *pick list* used to steer annotation effort, this is *everything actually
annotated* in train, which is what a detector should train on.

Usage:
    .venv/bin/python scripts/benchmarks/prepare_train_core.py
    # or import: from prepare_train_core import load_train_core
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS = REPO_ROOT / "data" / "metadata" / "splits.json"
TAXONOMY = REPO_ROOT / "data" / "metadata" / "taxonomy.json"
CATALOG = REPO_ROOT / "data" / "metadata" / "video_catalog.csv"
ANNOTATIONS = REPO_ROOT / "data" / "annotations"
FRAMES = REPO_ROOT / "data" / "frames"

DISTRACTOR_CLASSES = {"organic_debris"}

# JAMSTEC deep-sea ROV footage: use unblocked 2026-09-09 (permission email from
# JAMSTEC's data management office) -- these clips train normally now, no exclusion.
# See common.py's JAMSTEC_LICENSED_VIDEOS docstring for the attribution requirement
# that still applies (§2).


def taxonomy_classes(include_distractors: bool = False) -> list[dict]:
    classes = json.load(open(TAXONOMY))["classes"]
    if include_distractors:
        return classes
    return [c for c in classes if c["name"] not in DISTRACTOR_CLASSES]


def load_videos(video_filenames: list[str]) -> dict:
    """Merge an arbitrary list of verified (<stem>_cvat.xml) video filenames into one
    COCO GT, using the same category id space as common.py's load_eval_core() so a
    model trained on this and evaluated there shares one label space. load_train_core()
    is the frozen-split caller; run_kfold_cv.py is the other (per-fold train/val lists)."""
    catalog = pd.read_csv(CATALOG).set_index("filename")

    keep_classes = taxonomy_classes()
    name_to_id = {c["name"]: c["id"] for c in keep_classes}
    categories = [{"id": c["id"], "name": c["name"], "supercategory": c["supercategory"]} for c in keep_classes]

    images, annotations, image_conditions = [], [], {}
    img_id_offset = 0
    ann_id_offset = 0
    video_frame_paths: dict[int, Path] = {}
    used_videos = []

    for video_filename in video_filenames:
        stem = Path(video_filename).stem
        xml = ANNOTATIONS / stem / f"{stem}_cvat.xml"
        coco_path = ANNOTATIONS / stem / f"{stem}_coco.json"
        if not xml.exists() or not coco_path.exists():
            continue  # not yet manually verified -- SAM3 preann only, skip
        used_videos.append(video_filename)

        d = json.load(open(coco_path))
        local_cat = {c["id"]: c["name"] for c in d["categories"]}
        row = catalog.loc[video_filename] if video_filename in catalog.index else None

        local_to_global_img = {}
        for im in d["images"]:
            gid = im["id"] + img_id_offset
            local_to_global_img[im["id"]] = gid
            images.append({**im, "id": gid, "video": stem})
            video_frame_paths[gid] = FRAMES / stem / im["file_name"]
            image_conditions[gid] = {
                "video": stem,
                "lighting": row["lighting"] if row is not None else None,
                "sea_state": row["sea_state"] if row is not None else None,
                "viewpoint": row["viewpoint"] if row is not None else None,
                "density": row["density"] if row is not None else None,
                "scene": row["scene"] if row is not None else None,
            }

        for ann in d["annotations"]:
            cname = local_cat[ann["category_id"]]
            if cname in DISTRACTOR_CLASSES:
                continue
            ann_id_offset += 1
            annotations.append({
                **ann,
                "id": ann_id_offset,
                "image_id": local_to_global_img[ann["image_id"]],
                "category_id": name_to_id[cname],
            })

        img_id_offset += len(d["images"])

    coco = {
        "info": {"description": "SeaTrashVid paper-B detection/VIS train core"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    return {"coco": coco, "image_conditions": image_conditions, "video_frame_paths": video_frame_paths, "videos": used_videos}


def load_train_core() -> dict:
    """Every splits.json train-split video with a verified export -- the frozen-split
    training GT."""
    splits = json.load(open(SPLITS))["splits"]
    return load_videos(splits["train"])


if __name__ == "__main__":
    gt = load_train_core()
    n_img = len(gt["coco"]["images"])
    n_ann = len(gt["coco"]["annotations"])
    print(f"train core: videos={len(gt['videos']):2d} images={n_img:4d} annotations={n_ann:5d}")
