#!/usr/bin/env python3
"""Generate a run-dir (gt_coco.json + image_conditions.json + <model>_detections.json)
for a trained (supervised) paper-B detector, in exactly the format eval_zeroshot.py
already scores -- so paper-B's YOLO/RT-DETR/RF-DETR baselines get the same
independently-reimplemented pycocotools scoring paper A's zero-shot baselines got,
instead of trusting ultralytics' own model.val() per-class report.

Real bug this replaces: ultralytics' `maps_per_class` fills the slot for any class
absent from eval-core's ground truth with the model's *overall* mAP as a placeholder
rather than leaving it undefined -- confirmed on yolo11s_seatrashvid_v3's
final_metrics.json, where plastic_cup/fishing_net_rope/cloth (all 0 eval-core
instances) each print exactly 0.08881531187660643, the model's own overall mAP50-95,
byte-identical. A naive "average the 13 printed per-class numbers" reading of that
file is silently wrong for those three slots. Scoring independently with pycocotools
COCOeval -- the same algorithm eval_zeroshot.py already established and self-tested
against paper A -- sidesteps this: a category with zero GT keeps precision=-1
throughout accumulate() and is excluded from every mean with no placeholder involved.

Also supports a coarse supercategory rollup (--coarse): remaps every class to its
taxonomy.json supercategory (plastic/rubber/metal/glass/fishing_gear/wood/fabric/other)
before writing gt_coco.json/detections, so eval_zeroshot.py's normal scoring path
produces a coarse-grained AP table for free, no separate scorer needed.

Usage:
    .venv/bin/python scripts/benchmarks/run_detection_infer.py \\
        --weights results/detection/yolo11s_seatrashvid_clean_v1/weights/best.pt \\
        --model-type ultralytics --model-name yolo11s-clean --run-id 20260814_detection
    .venv/bin/python scripts/benchmarks/run_detection_infer.py \\
        --weights results/detection/rfdetr-nano_seatrashvid_clean_v1/checkpoint_best_total.pth \\
        --model-type rfdetr --model-name rfdetr-nano-clean --run-id 20260814_detection
    .venv/bin/python scripts/benchmarks/eval_zeroshot.py --run-id 20260814_detection
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, load_eval_core, taxonomy_classes  # noqa: E402

RESULTS = REPO_ROOT / "results" / "zeroshot_ovod"  # eval_zeroshot.py's run dir, reused verbatim


def coarsen_gt(coco: dict) -> tuple[dict, dict[int, int]]:
    """Remap fine categories -> supercategory categories. Returns the remapped GT dict
    plus a {fine_category_id: coarse_category_id} lookup for remapping detections too."""
    supercats = sorted({c["supercategory"] for c in coco["categories"]})
    coarse_id = {name: i + 1 for i, name in enumerate(supercats)}
    fine_to_coarse = {c["id"]: coarse_id[c["supercategory"]] for c in coco["categories"]}
    new_cats = [{"id": cid, "name": name, "supercategory": name} for name, cid in coarse_id.items()]
    new_anns = [{**a, "category_id": fine_to_coarse[a["category_id"]]} for a in coco["annotations"]]
    return {**coco, "categories": new_cats, "annotations": new_anns}, fine_to_coarse


def infer_ultralytics(weights: str, video_frame_paths: dict, imgsz: int, conf: float) -> list[dict]:
    from ultralytics import YOLO

    model = YOLO(weights)
    classes = taxonomy_classes()
    idx_to_taxid = {i: c["id"] for i, c in enumerate(classes)}
    dets = []
    for img_id, fp in sorted(video_frame_paths.items()):
        r = model.predict(source=str(fp), conf=conf, imgsz=imgsz, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xywh = r.boxes.xywh.tolist()
        clsids = r.boxes.cls.int().tolist()
        confs = r.boxes.conf.tolist()
        for (cx, cy, w, h), cid, sc in zip(xywh, clsids, confs):
            x, y = cx - w / 2, cy - h / 2
            dets.append({"image_id": img_id, "category_id": idx_to_taxid[cid],
                         "bbox": [x, y, w, h], "score": sc})
    return dets


def infer_rfdetr(checkpoint: str, video_frame_paths: dict, conf: float) -> list[dict]:
    from rfdetr import RFDETR

    model = RFDETR.from_checkpoint(checkpoint)
    classes = taxonomy_classes()
    idx_to_taxid = {i: c["id"] for i, c in enumerate(classes)}
    dets = []
    n_oob = 0
    for img_id, fp in sorted(video_frame_paths.items()):
        img = Image.open(fp).convert("RGB")
        det = model.predict(img, threshold=conf, include_source_image=False)
        for (x1, y1, x2, y2), sc, cid in zip(det.xyxy.tolist(), det.confidence.tolist(), det.class_id.tolist()):
            tax_id = idx_to_taxid.get(int(cid))
            if tax_id is None:
                # RF-DETR's class_id indexes the model's internal logit slots
                # (args.num_classes, padded), not the 13-entry class_names list --
                # at conf=0.001 an unused padding slot occasionally wins the argmax.
                # Not a real 14th class; drop it as noise rather than crash.
                n_oob += 1
                continue
            dets.append({"image_id": img_id, "category_id": tax_id,
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(sc)})
    if n_oob:
        print(f"infer_rfdetr: dropped {n_oob} out-of-taxonomy-range detections (padding-slot noise)")
    return dets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="ultralytics .pt path or RF-DETR .pth checkpoint")
    ap.add_argument("--model-type", choices=["ultralytics", "rfdetr"], required=True)
    ap.add_argument("--model-name", required=True, help="stem written to <run-id>/<model-name>_detections.json")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--imgsz", type=int, default=960, help="ultralytics only")
    ap.add_argument("--conf", type=float, default=0.001, help="low floor -- full PR curve, matches paper A")
    ap.add_argument("--coarse", action="store_true",
                     help="remap fine classes to taxonomy.json supercategories before writing")
    args = ap.parse_args()

    run_dir = RESULTS / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    gt = load_eval_core()
    coco = gt["coco"]
    fine_to_coarse = None
    if args.coarse:
        coco, fine_to_coarse = coarsen_gt(coco)

    gt_path = run_dir / "gt_coco.json"
    if gt_path.exists():
        # eval_zeroshot.py always reads this fixed filename with no coarse-awareness,
        # so a fine and a coarse invocation must never share a run-id (the convention
        # already used in practice, e.g. 20260814_detection_clean vs
        # ..._clean_coarse) -- catch a same-run-id mix here instead of silently
        # scoring detections against a category-id space GT was never rewritten to.
        existing_n_cats = len(json.load(open(gt_path))["categories"])
        if existing_n_cats != len(coco["categories"]):
            raise SystemExit(
                f"{gt_path} has {existing_n_cats} categories but this invocation "
                f"(--coarse={args.coarse}) expects {len(coco['categories'])} -- fine and "
                f"coarse runs must use different --run-id values, not share one."
            )
    else:
        json.dump(coco, open(gt_path, "w"))
    cond_path = run_dir / "image_conditions.json"
    if not cond_path.exists():
        json.dump({str(k): v for k, v in gt["image_conditions"].items()}, open(cond_path, "w"))

    if args.model_type == "ultralytics":
        dets = infer_ultralytics(args.weights, gt["video_frame_paths"], args.imgsz, args.conf)
    else:
        dets = infer_rfdetr(args.weights, gt["video_frame_paths"], args.conf)

    if fine_to_coarse is not None:
        for d in dets:
            d["category_id"] = fine_to_coarse[d["category_id"]]

    det_path = run_dir / f"{args.model_name}_detections.json"
    json.dump(dets, open(det_path, "w"))

    config = {
        "script": "run_detection_infer.py", "weights": args.weights, "model_type": args.model_type,
        "conf": args.conf, "imgsz": args.imgsz, "coarse": args.coarse,
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode().strip(),
    }
    yaml.safe_dump(config, open(run_dir / f"{args.model_name}_infer_config.yaml", "w"))
    print(f"{args.model_name}: {len(dets)} detections -> {det_path}")


if __name__ == "__main__":
    main()
