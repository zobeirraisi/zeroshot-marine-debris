"""Committee-to-student distillation pilot (paper-A resubmission, contribution C2).

Per grouped fold of the 109-video pool (kfold_splits.json): the fold is the test set; of
the remaining training videos, ``--budget`` are *labeled* (human GT) and the rest are
treated as *unlabeled* and receive TMC pseudo-labels computed from stored zero-shot
detections (``--pool-run-dir``; no extra inference). Two arms share one recipe:

* ``sup``      train on the labeled videos only
* ``sup+tmc``  labeled videos + TMC pseudo-labels on the unlabeled training videos

Choices made so the test fold never influences training (reviewers R4/R8):
* labeled videos are drawn by whole source groups with a fixed seed;
* the pseudo-label score threshold maximizes class-agnostic F1 (IoU 0.5) of TMC against
  the *labeled* videos' GT -- never the test fold;
* training runs a fixed number of epochs and the *last* checkpoint is scored (no early
  stopping / best-checkpoint selection on the test fold; ultralytics' val split is set
  to the labeled videos, which only drives its logging).

Outputs (``results/student/<run-id>/``): config.yaml, per-arm detections and a
summary.csv with class-aware and class-agnostic AP on the test fold, plus the TMC teacher
itself on the same test videos for reference.

    .venv/bin/python scripts/benchmarks/student_pilot.py --fold 0 --budget 5 --dry-run
    .venv/bin/python scripts/benchmarks/student_pilot.py --fold 0 --budget 5 --run-id pilot_f0_b5
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tmc  # noqa: E402
from common import REPO_ROOT, taxonomy_classes  # noqa: E402
from export_yolo_dataset import export_split  # noqa: E402
from ops_metrics import nms_agnostic  # noqa: E402
from prepare_train_core import load_videos  # noqa: E402

KFOLD = REPO_ROOT / "data/metadata/kfold_splits.json"
CATALOG = REPO_ROOT / "data/metadata/video_catalog.csv"
DATA_ROOT = REPO_ROOT / "data/student_dataset"
RESULTS = REPO_ROOT / "results/student"
MODELS = {"rtdetr-l": "rtdetr-l.pt", "yolo11s": "yolo11s.pt"}


def pick_labeled(train_videos: list[str], budget: int, seed: int) -> list[str]:
    """Whole source groups, shuffled with ``seed``, until ``budget`` videos are labeled."""
    cat = pd.read_csv(CATALOG)
    group_of = dict(zip(cat["filename"], cat["source_group"].astype(str)))
    groups = defaultdict(list)
    for v in train_videos:
        groups[group_of.get(v, v)].append(v)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    out: list[str] = []
    for k in keys:
        if len(out) >= budget:
            break
        out.extend(sorted(groups[k]))
    return out


def key_map(gt: dict) -> dict[tuple[str, str], int]:
    """(video stem, frame file name) -> image id, to move detections between GT id spaces."""
    return {(im["video"], im["file_name"]): im["id"] for im in gt["coco"]["images"]}


def tmc_pool(run_dir: Path, sources: str) -> tuple[list[dict], dict]:
    """TMC + vote (one class per object) over the stored pool detections."""
    gt_pool = json.loads((run_dir / "gt_coco.json").read_text())
    names = tmc.SOURCE_SETS.get(sources) or sources.split(",")
    cl, sc = tmc.run_tmc(tmc.load_sources(run_dir, names), tmc.frames_from_gt(gt_pool), "vote")
    return tmc.to_detections(cl, sc), gt_pool


def remap(dets: list[dict], gt_from: dict, to_keys: dict[tuple[str, str], int]) -> list[dict]:
    by_id = {im["id"]: (im["video"], im["file_name"]) for im in gt_from["images"]}
    out = []
    for d in dets:
        k = by_id.get(d["image_id"])
        if k in to_keys:
            out.append({**d, "image_id": to_keys[k]})
    return out


def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1) - inter + 1e-9)


def f1_threshold(dets: list[dict], gt: dict) -> tuple[float, float]:
    """Score threshold maximizing class-agnostic F1 at IoU 0.5 (greedy matching per image)."""
    gts = defaultdict(list)
    for a in gt["coco"]["annotations"]:
        gts[a["image_id"]].append(a["bbox"])
    n_gt = sum(len(v) for v in gts.values())
    by_img = defaultdict(list)
    for d in nms_agnostic([dict(x) for x in dets]):
        by_img[d["image_id"]].append(d)
    scores, tps = [], []
    for im, ds in by_img.items():
        ds.sort(key=lambda d: -d["score"])
        g = np.array(gts.get(im, []), dtype=float).reshape(-1, 4)
        used = np.zeros(len(g), dtype=bool)
        ious = iou_xywh(np.array([d["bbox"] for d in ds], dtype=float), g) if len(g) else None
        for i, d in enumerate(ds):
            tp = 0
            if ious is not None:
                cand = np.where(~used & (ious[i] >= 0.5))[0]
                if len(cand):
                    used[cand[ious[i, cand].argmax()]] = True
                    tp = 1
            scores.append(d["score"]); tps.append(tp)
    order = np.argsort(-np.array(scores))
    s, t = np.array(scores)[order], np.array(tps)[order]
    ctp = np.cumsum(t)
    f1 = 2 * ctp / (np.arange(1, len(t) + 1) + n_gt)
    k = int(f1.argmax())
    return float(s[k]), float(f1[k])


def to_gt_with(gt: dict, dets: list[dict], thr: float) -> dict:
    """Copy of a load_videos() GT whose annotations are the detections scoring >= thr. Only
    frames with at least one pseudo-box are kept: an unlabeled frame without one would be
    trained as pure background and teach the student to suppress what the teacher missed."""
    anns = [{"id": i + 1, "image_id": d["image_id"], "category_id": d["category_id"], "bbox": d["bbox"],
             "area": d["bbox"][2] * d["bbox"][3], "iscrowd": 0}
            for i, d in enumerate(x for x in dets if x["score"] >= thr)]
    keep = {a["image_id"] for a in anns}
    images = [im for im in gt["coco"]["images"] if im["id"] in keep]
    paths = {k: v for k, v in gt["video_frame_paths"].items() if k in keep}
    return {**gt, "coco": {**gt["coco"], "images": images, "annotations": anns}, "video_frame_paths": paths}


def merge_gt(a: dict, b: dict) -> dict:
    """Concatenate two load_videos() results (disjoint videos) into one id space."""
    off = max(im["id"] for im in a["coco"]["images"]) + 1
    aoff = max([x["id"] for x in a["coco"]["annotations"]] or [0]) + 1
    images = a["coco"]["images"] + [{**im, "id": im["id"] + off} for im in b["coco"]["images"]]
    anns = a["coco"]["annotations"] + [{**x, "id": x["id"] + aoff, "image_id": x["image_id"] + off}
                                       for x in b["coco"]["annotations"]]
    paths = {**a["video_frame_paths"], **{k + off: v for k, v in b["video_frame_paths"].items()}}
    return {**a, "coco": {**a["coco"], "images": images, "annotations": anns}, "video_frame_paths": paths}


def export(gt_train: dict, gt_val: dict, out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    classes = taxonomy_classes()
    name_to_yolo = {c["id"]: i for i, c in enumerate(classes)}
    export_split(gt_train, out / "images/train", out / "labels/train", name_to_yolo)
    export_split(gt_val, out / "images/val", out / "labels/val", name_to_yolo)
    names = "\n".join(f"  {i}: {c['name']}" for i, c in enumerate(classes))
    (out / "dataset.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    return out


def ap_pair(gt_coco: dict, dets: list[dict]) -> dict:
    """Class-aware and class-agnostic COCO AP / AP50 (agnostic: NMS 0.5 across classes)."""
    out = {}
    agn_gt = {**gt_coco, "categories": [{"id": 1, "name": "debris"}],
              "annotations": [{**a, "category_id": 1} for a in gt_coco["annotations"]]}
    agn_dt = [{**d, "category_id": 1} for d in nms_agnostic([dict(x) for x in dets])]
    for tag, g, d in (("aware", gt_coco, dets), ("agnostic", agn_gt, agn_dt)):
        with contextlib.redirect_stdout(io.StringIO()):
            G = COCO(); G.dataset = g; G.createIndex()
            if not d:
                out[f"AP_{tag}"] = out[f"AP50_{tag}"] = 0.0
                continue
            E = COCOeval(G, G.loadRes(d), "bbox"); E.evaluate(); E.accumulate(); E.summarize()
        out[f"AP_{tag}"], out[f"AP50_{tag}"] = round(float(E.stats[0]), 4), round(float(E.stats[1]), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--budget", type=int, default=5, help="labeled training videos")
    ap.add_argument("--arms", default="sup,sup+tmc")
    ap.add_argument("--pool-run-dir", type=Path, default=REPO_ROOT / "results/zeroshot_ovod/pool_v1")
    ap.add_argument("--sources", default="canon4", help="TMC committee (tmc.SOURCE_SETS name or list)")
    ap.add_argument("--model", choices=list(MODELS), default="rtdetr-l")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dry-run", action="store_true", help="build datasets and the teacher row, no training")
    args = ap.parse_args()
    run_id = args.run_id or f"f{args.fold}_b{args.budget}_{args.model}_{args.sources}"
    out_dir = RESULTS / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    folds = json.load(open(KFOLD))["folds"]
    test_videos = folds[str(args.fold)]
    train_videos = sorted(v for k, f in folds.items() if k != str(args.fold) for v in f)
    labeled = pick_labeled(train_videos, args.budget, args.seed)
    unlabeled = [v for v in train_videos if v not in labeled]
    print(f"fold {args.fold}: test {len(test_videos)} | labeled {len(labeled)} | unlabeled {len(unlabeled)}")

    gt_lab, gt_unl, gt_test = load_videos(labeled), load_videos(unlabeled), load_videos(test_videos)
    teacher, gt_pool = tmc_pool(args.pool_run_dir, args.sources)
    thr, f1 = f1_threshold(remap(teacher, gt_pool, key_map(gt_lab)), gt_lab)
    pseudo = remap(teacher, gt_pool, key_map(gt_unl))
    n_pseudo = sum(d["score"] >= thr for d in pseudo)
    print(f"pseudo-label threshold {thr:.3f} (labeled-video F1 {f1:.3f}); {n_pseudo} pseudo boxes on "
          f"{len(gt_unl['coco']['images'])} unlabeled frames (GT there: {len(gt_unl['coco']['annotations'])}, unused)")

    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode().strip()
    cfg = {**{k: str(v) for k, v in vars(args).items()}, "git_hash": git_hash, "labeled_videos": labeled,
           "unlabeled_videos": unlabeled, "test_videos": test_videos, "pseudo_threshold": thr,
           "pseudo_threshold_f1_on_labeled": f1, "n_pseudo_boxes": int(n_pseudo),
           "pseudo_frames": "unlabeled frames with >= 1 pseudo-box only",
           "recipe": f"ultralytics {args.model}: AdamW lr0=3e-4 mosaic=1.0 wd=1e-3, fixed {args.epochs} "
                     f"epochs, imgsz {args.imgsz}, last.pt scored (no selection on the test fold)"}
    yaml.safe_dump(cfg, open(out_dir / "config.yaml", "w"), sort_keys=False)

    rows = [{"arm": "teacher (TMC)", **ap_pair(gt_test["coco"], remap(teacher, gt_pool, key_map(gt_test)))}]
    for arm in args.arms.split(","):
        train_gt = gt_lab if arm == "sup" else merge_gt(gt_lab, to_gt_with(gt_unl, pseudo, thr))
        ds = export(train_gt, gt_lab, DATA_ROOT / f"{run_id}_{arm.replace('+', '_')}")
        n_imgs = len(train_gt["coco"]["images"]); n_boxes = len(train_gt["coco"]["annotations"])
        print(f"[{arm}] dataset {ds}: {n_imgs} train frames, {n_boxes} boxes")
        if args.dry_run:
            continue
        from ultralytics import YOLO

        from run_detection_infer import infer_ultralytics

        name = f"{run_id}_{arm.replace('+', '_')}"
        YOLO(MODELS[args.model]).train(
            data=str(ds / "dataset.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            seed=args.seed, deterministic=True, patience=0, optimizer="AdamW", lr0=0.0003, mosaic=1.0,
            weight_decay=0.001, project=str(out_dir), name=name, exist_ok=True)
        dets = infer_ultralytics(str(out_dir / name / "weights/last.pt"), gt_test["video_frame_paths"],
                                 imgsz=args.imgsz, conf=0.001)
        (out_dir / f"{arm.replace('+', '_')}_test_detections.json").write_text(json.dumps(dets))
        rows.append({"arm": arm, "train_frames": n_imgs, "train_boxes": n_boxes, **ap_pair(gt_test["coco"], dets)})
        pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "summary.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
