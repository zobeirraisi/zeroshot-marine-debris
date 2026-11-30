"""Shared eval-core loading for the paper-A zero-shot OVOD benchmark (PLAN.md W4-5).

Merges the per-video COCO ground truth for every video in `eval_core.json` into a
single COCO GT restricted to real detection-target classes (drops `organic_debris`,
a documented non-trash distractor class per taxonomy.json), and attaches each image's
video_catalog.csv condition tags (lighting/sea_state/viewpoint/density) for the
per-condition breakdown in eval_zeroshot.py.

Usage:
    from common import load_eval_core, class_prompts, REPO_ROOT
    gt = load_eval_core()  # dict: coco (dict), image_conditions (dict[img_id -> row])
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_CORE = REPO_ROOT / "data" / "metadata" / "eval_core.json"
KFOLD = REPO_ROOT / "data" / "metadata" / "kfold_splits.json"
TAXONOMY = REPO_ROOT / "data" / "metadata" / "taxonomy.json"
CATALOG = REPO_ROOT / "data" / "metadata" / "video_catalog.csv"
ANNOTATIONS = REPO_ROOT / "data" / "annotations"
FRAMES = REPO_ROOT / "data" / "frames"

# organic_debris is an explicit non-trash distractor (taxonomy.json); never a
# detection target. cloth has 0 instances in the current catalog but is kept in
# prompts/categories for completeness (its AP will be undefined/NaN -- expected).
DISTRACTOR_CLASSES = {"organic_debris"}

# JAMSTEC deep-sea ROV footage: permission granted 2026-09-09 (email from JAMSTEC's
# data management office, Hajime Kawakami) -- academic-research use requires no
# request-form procedure, and Zobeir's call the same day is to fully unblock these
# clips, including in release archives (supersedes the 2026-07-19/2026-08-04 hold
# pulling them from eval_core.json/dense_core.json pending permission -- see §2).
# NOTE: JAMSTEC's terms require attribution ("clearly indicate the source of or the
# copyright information of the licensed image") in any material the images appear
# in -- any release archive or manuscript using these clips must credit JAMSTEC
# (J-EDI, https://www.godac.jamstec.go.jp/jedi/e/index.html) per-clip. This set is
# now kept for that attribution bookkeeping and for provenance/manifest purposes,
# not as an exclusion list. Single canonical copy: prepare_train_core.py and
# make_kfold_splits.py used to keep independent hand-duplicated exclusion copies of
# this set ("kept in sync manually"), which is exactly the failure mode a licensing
# list must not have -- import from here instead of redefining.
JAMSTEC_LICENSED_VIDEOS = {
    "can_1.mp4", "plant_plastic_1.mp4", "plastic_bag_green_1.mp4",
    "plastic_bag_many_1.mp4", "plastic_bag_many_2.mp4", "plastic_bag_many_3.mp4",
    "plastic_bag_many_4.mp4", "artificial debrisplastic bottle PET-PETE2_1.mp4",
    "beverage can fishing net_1.mp4", "beverage can fishing net_2.mp4", "cutted_1.mp4",
    "plastci_bag_occluded_1.mp4", "plastic_bag_1.mp4", "plastic_tire_1.mp4", "tire_1.mp4",
}

# Clips excluded from the public release (not redistributable).
PEXELS_VIDEOS: set[str] = set()  # withheld in the public release

# Clips excluded from the public release (not redistributable).
SUSPECT_PEXELS: set[str] = set()  # withheld in the public release
NON_RELEASABLE_VIDEOS = PEXELS_VIDEOS | SUSPECT_PEXELS


def _annotation_stem(video_filename: str) -> str:
    """eval_core.json's raw-video filenames keep stray " (1)" suffixes that the
    annotation/frames folders had already dropped (see CLAUDE.md Session Log
    2026-07-18); strip it after trying the literal stem first."""
    stem = Path(video_filename).stem
    if (ANNOTATIONS / stem).exists():
        return stem
    stripped = stem.replace(" (1)", "")
    if (ANNOTATIONS / stripped).exists():
        return stripped
    raise FileNotFoundError(f"no annotation folder for {video_filename!r} (tried {stem!r}, {stripped!r})")


def excluded_video_stems(excluded_filenames: set[str]) -> set[str]:
    """Map a set of raw-video filenames (e.g. PEXELS_VIDEOS) to the 'video' field
    stems used in gt_coco.json / image_conditions.json, tolerating the same stray
    ' (1)' suffix quirk _annotation_stem() works around."""
    stems = set()
    for fn in excluded_filenames:
        stem = Path(fn).stem
        stems.add(stem)
        stems.add(stem.replace(" (1)", ""))
    return stems


def filter_coco_by_video(coco: dict, excluded_stems: set[str]) -> tuple[dict, set[int]]:
    """Return a copy of a COCO dict with images/annotations for any video in
    excluded_stems removed, plus the set of dropped image ids (for filtering a
    matching image_conditions.json or *_detections.json result file)."""
    keep_images = [im for im in coco["images"] if im.get("video") not in excluded_stems]
    keep_ids = {im["id"] for im in keep_images}
    dropped_ids = {im["id"] for im in coco["images"]} - keep_ids
    filtered = dict(coco)
    filtered["images"] = keep_images
    filtered["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep_ids]
    return filtered, dropped_ids


def filter_detections_by_image(detections: list[dict], dropped_ids: set[int]) -> list[dict]:
    return [d for d in detections if d["image_id"] not in dropped_ids]


ANNOTATION_FPS = 6.0  # extract_frames.py default: every round(native/6)-th native frame


def annotated_fps(native_fps: float, target: float = ANNOTATION_FPS) -> float:
    """Frame rate of the annotated frame sequence of a clip: extract_frames.py keeps every
    ``round(native / target)``-th native frame, so a 29.97-fps clip is annotated at 5.994 fps
    and a 15-fps clip at 7.5 fps. Use this, not the native rate, to turn annotated frames
    into seconds of video (fixed 2026-11-04: ops_metrics.py and recall_vs_fa.py had used the
    native rate, which understated footage length and overstated per-minute rates ~5x)."""
    return native_fps / max(1, round(native_fps / target))


def taxonomy_classes(include_distractors: bool = False) -> list[dict]:
    classes = json.load(open(TAXONOMY, encoding="utf-8"))["classes"]
    if include_distractors:
        return classes
    return [c for c in classes if c["name"] not in DISTRACTOR_CLASSES]


def class_prompts() -> dict[str, str]:
    """category name -> single canonical natural-language prompt (underscores -> spaces).
    One prompt per class keeps the four models directly comparable; catalog_terms
    stay available in taxonomy.json for anyone who wants a prompt-ensembling ablation."""
    return {c["name"]: c["name"].replace("_", " ") for c in taxonomy_classes()}


def pool_videos() -> tuple[list[str], set[str]]:
    """The 109-video human-verified pool (every video in kfold_splits.json) and its
    underwater subset (catalog viewpoint == 'underwater'; 58 of 109). Used by the paper-A
    resubmission, which evaluates on the whole pool instead of the 30-video eval core."""
    folds = json.load(open(KFOLD))["folds"]
    videos = sorted(v for f in folds.values() for v in f)
    catalog = pd.read_csv(CATALOG).set_index("filename")
    under_set = {v for v in videos if v in catalog.index and catalog.loc[v, "viewpoint"] == "underwater"}
    return videos, under_set


def load_eval_core(underwater: str = "include", core: str = "eval") -> dict:
    """underwater: 'include' (default, all 30 core videos) | 'exclude' (surface-only,
    20 videos) | 'only' (the 10-video underwater_subset) -- mirrors CLAUDE.md's
    surface-vs-underwater scope split so callers can report both readings.
    core: 'eval' (eval_core.json, the submitted paper-A benchmark) | 'pool' (all 109
    annotated videos, see pool_videos()) | 'flow' (FloW-Img test split, external set,
    see load_flow_core())."""
    if core == "flow":
        return load_flow_core(underwater)
    if core == "iwhr":
        return load_iwhr_core(underwater)
    if core == "field":
        return load_field_core(underwater)
    if core == "field_clean":
        return load_field_core(underwater, subset="clean")
    if core == "eval":
        meta = json.load(open(EVAL_CORE))
        videos = meta["videos"]
        under_set = set(meta["_meta"]["underwater_subset"]["videos"])
    elif core == "pool":
        videos, under_set = pool_videos()
    else:
        raise ValueError(f"core must be eval/pool/flow, got {core!r}")
    if underwater == "exclude":
        videos = [v for v in videos if v not in under_set]
    elif underwater == "only":
        videos = [v for v in videos if v in under_set]
    elif underwater != "include":
        raise ValueError(f"underwater must be include/exclude/only, got {underwater!r}")

    catalog = pd.read_csv(CATALOG).set_index("filename")

    keep_classes = taxonomy_classes()
    name_to_id = {c["name"]: c["id"] for c in keep_classes}
    categories = [{"id": c["id"], "name": c["name"], "supercategory": c["supercategory"]} for c in keep_classes]

    images, annotations, image_conditions = [], [], {}
    img_id_offset = 0
    ann_id_offset = 0
    video_frame_paths: dict[int, Path] = {}

    for video_filename in videos:
        stem = _annotation_stem(video_filename)
        coco_path = ANNOTATIONS / stem / f"{stem}_coco.json"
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
                "underwater": video_filename in under_set,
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
        "info": {"description": f"SeaTrashVid paper-A zero-shot {core} core", "eval_core_underwater_mode": underwater},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    return {"coco": coco, "image_conditions": image_conditions, "video_frame_paths": video_frame_paths, "videos": videos}


def load_flow_core(underwater: str = "include", split: str = "test") -> dict:
    """FloW-Img (inland water, all surface) in load_eval_core()'s return shape, so the
    zero-shot / TMC scripts run on it unchanged. GT keeps the full taxonomy as categories
    (detections are scored against it) with FloW's single ``bottle`` class mapped to
    ``plastic_bottle``; only the class-agnostic reading is a fair zero-shot comparison,
    since FloW's label set is not ours."""
    from flow_img import FLOW_ROOT, voc_to_coco

    if underwater == "only":
        raise ValueError("FloW-Img has no underwater images")
    flow = voc_to_coco(split)
    keep_classes = taxonomy_classes()
    bottle_id = {c["name"]: c["id"] for c in keep_classes}["plastic_bottle"]
    coco = {
        "info": {"description": f"FloW-Img {split} as paper-A external core (bottle -> plastic_bottle)",
                 "eval_core_underwater_mode": underwater},
        "licenses": flow["licenses"],
        "images": flow["images"],
        "annotations": [{**a, "category_id": bottle_id} for a in flow["annotations"]],
        "categories": [{"id": c["id"], "name": c["name"], "supercategory": c["supercategory"]} for c in keep_classes],
    }
    image_conditions = {im["id"]: {"video": im["video"], "source_group": im["source_group"], "underwater": False,
                                   "lighting": None, "sea_state": None, "viewpoint": None, "density": None,
                                   "scene": "inland"} for im in flow["images"]}
    video_frame_paths = {im["id"]: FLOW_ROOT / im["file_name"] for im in flow["images"]}
    return {"coco": coco, "image_conditions": image_conditions, "video_frame_paths": video_frame_paths,
            "videos": [im["video"] for im in flow["images"]]}


def load_iwhr_core(underwater: str = "include", group: str = "source_group") -> dict:
    """IWHR_AI_Label_Floater_V1 (all 3,000 stills, external, class-agnostic only) in
    load_eval_core()'s return shape; ``floater`` is mapped to ``other_trash``. Built by
    iwhr_img.py; ``group`` picks the bootstrap unit stored as each image's source_group
    (``source_group`` = annotation batch, ``dup_group`` = near-duplicate cluster)."""
    from iwhr_img import IWHR_COCO, IWHR_ROOT

    if underwater == "only":
        raise ValueError("IWHR has no underwater images")
    src = json.loads(IWHR_COCO.read_text())
    keep_classes = taxonomy_classes()
    other_id = {c["name"]: c["id"] for c in keep_classes}["other_trash"]
    images = [{**im, "source_group": im[group]} for im in src["images"]]
    coco = {
        "info": {"description": f"IWHR floater as paper-A external core (floater -> other_trash, groups={group})",
                 "eval_core_underwater_mode": underwater},
        "licenses": src["licenses"], "images": images,
        "annotations": [{**a, "category_id": other_id} for a in src["annotations"]],
        "categories": [{"id": c["id"], "name": c["name"], "supercategory": c["supercategory"]} for c in keep_classes],
    }
    image_conditions = {im["id"]: {"video": im["video"], "source_group": im["source_group"], "underwater": False,
                                   "lighting": None, "sea_state": None, "viewpoint": None, "density": None,
                                   "scene": "inland"} for im in images}
    video_frame_paths = {im["id"]: IWHR_ROOT / im["file_name"] for im in images}
    return {"coco": coco, "image_conditions": image_conditions, "video_frame_paths": video_frame_paths,
            "videos": [im["video"] for im in images]}


FIELD_ROOT = REPO_ROOT / "data" / "field_chabahar"
FIELD_MANIFEST = FIELD_ROOT / "field_images.json"
FIELD_GT = FIELD_ROOT / "field_gt_coco.json"


def load_field_core(underwater: str = "include", subset: str = "infer") -> dict:
    """Chabahar field test (own footage, 2026-11-04; field_chabahar.py) in load_eval_core()'s
    return shape. ``subset``: 'infer' = the frames the detectors run on (5-frame bursts around
    each labeled frame, every frame of debris-free sessions); 'labeled' = the hand-labeled
    frames only (scoring); 'all' = every extracted 6-fps frame. Annotations come from
    field_gt_coco.json once the CVAT labels are converted; until then the GT is empty, which
    is fine for inference (run_zeroshot.py never scores)."""
    if underwater == "only":
        raise ValueError("the field test has no underwater footage")
    meta = json.loads(FIELD_MANIFEST.read_text())
    if subset == "clean":
        images = [im for im in meta["images"] if im.get("infer") and im.get("debris_free")]
    else:
        images = [im for im in meta["images"] if subset == "all" or im.get(subset)]
    keep_classes = taxonomy_classes()
    categories = [{"id": c["id"], "name": c["name"], "supercategory": c["supercategory"]} for c in keep_classes]
    annotations = []
    if FIELD_GT.exists():
        ids = {im["id"] for im in images}
        annotations = [a for a in json.loads(FIELD_GT.read_text())["annotations"] if a["image_id"] in ids]
    coco = {"info": {"description": f"Chabahar field test ({subset} frames)", "eval_core_underwater_mode": underwater},
            "licenses": [], "images": images, "annotations": annotations, "categories": categories}
    image_conditions = {im["id"]: {"video": im["video"], "source_group": im["source_group"], "underwater": False,
                                   "lighting": None, "sea_state": None, "viewpoint": im["site"], "density": None,
                                   "scene": "coastal"} for im in images}
    video_frame_paths = {im["id"]: FIELD_ROOT / "frames" / im["file_name"] for im in images}
    return {"coco": coco, "image_conditions": image_conditions, "video_frame_paths": video_frame_paths,
            "videos": sorted({im["video"] for im in images})}


if __name__ == "__main__":
    for mode in ("include", "exclude", "only"):
        gt = load_eval_core(mode)
        n_img = len(gt["coco"]["images"])
        n_ann = len(gt["coco"]["annotations"])
        print(f"{mode:8s} videos={len(gt['videos']):2d} images={n_img:4d} annotations={n_ann:5d}")
    print("prompts:", class_prompts())
