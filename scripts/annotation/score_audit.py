#!/usr/bin/env python3
"""Score a returned independent annotation audit against the released labels.

Companion to make_audit_sample.py. Once a second annotator has labelled the blind sample
and exported `audit_export.xml` ("CVAT for images 1.1"), this quantifies two things the
peer review asked for:

1. **Agreement between annotators.** Instance-level precision/recall/F1 of the audit
   labels against the released labels at IoU 0.5 (treating neither as ground truth --
   the metric is symmetric in interpretation even though it is computed directionally),
   plus label agreement on matched pairs and a per-class breakdown. Reported as an
   agreement statistic, not an accuracy: the released labels are not a gold standard.

2. **Whether SAM3 pre-annotation biased the benchmark.** The sharper question is not how
   well the two annotators agree in general, but whether SAM3-PCS's measured advantage
   depends on labels its own predecessor produced. So the audit frames are re-scored for
   every benchmarked detector twice -- against the released labels and against the
   independent labels -- and the *change in each model's AP* is compared. If SAM3-PCS's
   AP falls disproportionately when the SAM3-derived labels are replaced, that is direct
   evidence of the bias; if all models shift together, the shift reflects annotator
   disagreement in general rather than a pipeline artifact.

Usage:
    .venv/bin/python scripts/annotation/score_audit.py \
        --export data/annotation_audit/audit_export.xml --run-id 20260718
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from common import REPO_ROOT, load_eval_core, taxonomy_classes  # noqa: E402

AUDIT_DIR = REPO_ROOT / "data" / "annotation_audit"
RESULTS = REPO_ROOT / "results" / "zeroshot_ovod"


def parse_cvat_images(xml_path: Path) -> dict[str, list[dict]]:
    """blind filename -> [{'label', 'bbox' (xywh)}]. Accepts boxes and polygons."""
    root = ET.parse(xml_path).getroot()
    out: dict[str, list[dict]] = defaultdict(list)
    for image in root.findall(".//image"):
        name = Path(image.get("name", "")).name
        for box in image.findall("box"):
            x1, y1 = float(box.get("xtl")), float(box.get("ytl"))
            x2, y2 = float(box.get("xbr")), float(box.get("ybr"))
            out[name].append({"label": box.get("label"), "bbox": [x1, y1, x2 - x1, y2 - y1]})
        for poly in image.findall("polygon"):
            pts = [tuple(map(float, p.split(","))) for p in poly.get("points", "").split(";") if p]
            if not pts:
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            out[name].append({"label": poly.get("label"),
                              "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]})
        out.setdefault(name, [])
    return dict(out)


def iou_xywh(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def greedy_match(a: list[dict], b: list[dict], thresh: float = 0.5):
    """Greedy highest-IoU matching between two instance lists, class-agnostic, so that
    class disagreement on a spatially-matched object is measurable rather than counted
    twice as one miss plus one false positive."""
    pairs, used_b = [], set()
    cands = sorted(
        ((iou_xywh(x["bbox"], y["bbox"]), i, j) for i, x in enumerate(a) for j, y in enumerate(b)),
        reverse=True,
    )
    used_a = set()
    for iou, i, j in cands:
        if iou < thresh or i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j, iou))
    return pairs, used_a, used_b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, default=AUDIT_DIR / "audit_export.xml")
    ap.add_argument("--key", type=Path, default=AUDIT_DIR / "audit_key.json")
    ap.add_argument("--run-id", default="20260718")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--models", nargs="+",
                     default=["grounding-dino", "owlv2", "sam3-pcs", "yolo-world"])
    args = ap.parse_args()

    if not args.export.exists():
        raise SystemExit(f"no audit export at {args.export} -- run the CVAT pass first "
                         f"(see {AUDIT_DIR / 'README_FOR_ANNOTATOR.md'})")

    key = json.load(open(args.key))
    audit = parse_cvat_images(args.export)
    gt = load_eval_core()

    released: dict[int, list[dict]] = defaultdict(list)
    cat_name = {c["id"]: c["name"] for c in gt["coco"]["categories"]}
    for a in gt["coco"]["annotations"]:
        released[a["image_id"]].append({"label": cat_name[a["category_id"]], "bbox": a["bbox"]})

    # ---- 1. annotator agreement -------------------------------------------------
    tp = fp = fn = label_agree = 0
    per_class = defaultdict(lambda: {"matched": 0, "label_agree": 0, "released_only": 0, "audit_only": 0})
    for frame in key["frames"]:
        rel = released.get(frame["image_id"], [])
        aud = audit.get(frame["blind_name"], [])
        pairs, used_r, used_a = greedy_match(rel, aud, args.iou)
        tp += len(pairs)
        fn += len(rel) - len(used_r)
        fp += len(aud) - len(used_a)
        for i, j, _ in pairs:
            agree = rel[i]["label"] == aud[j]["label"]
            label_agree += int(agree)
            per_class[rel[i]["label"]]["matched"] += 1
            per_class[rel[i]["label"]]["label_agree"] += int(agree)
        for i, r in enumerate(rel):
            if i not in used_r:
                per_class[r["label"]]["released_only"] += 1
        for j, a_ in enumerate(aud):
            if j not in used_a:
                per_class[a_["label"]]["audit_only"] += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    print("=== annotator agreement (audit vs released labels) ===")
    print(f"  frames                 {len(key['frames'])}")
    print(f"  released instances     {tp + fn}")
    print(f"  audit instances        {tp + fp}")
    print(f"  spatially matched      {tp}  (IoU >= {args.iou})")
    print(f"  released-only          {fn}")
    print(f"  audit-only             {fp}")
    print(f"  localization F1        {f1:.3f}  (P {precision:.3f} / R {recall:.3f})")
    print(f"  class agreement on matched pairs  {label_agree / max(tp, 1):.3f}")

    pc = pd.DataFrame([{"class": k, **v} for k, v in sorted(per_class.items())])
    pc["class_agreement"] = (pc["label_agree"] / pc["matched"].replace(0, np.nan)).round(3)
    print("\n=== per class ===")
    print(pc.to_string(index=False))

    # ---- 2. does the detector ranking depend on whose labels are used? ----------
    name_to_id = {c["name"]: c["id"] for c in gt["coco"]["categories"]}
    audit_images, audit_anns = [], []
    ann_id = 0
    for frame in key["frames"]:
        img_id = frame["image_id"]
        im = next(i for i in gt["coco"]["images"] if i["id"] == img_id)
        audit_images.append(im)
        for inst in audit.get(frame["blind_name"], []):
            if inst["label"] not in name_to_id:
                continue  # distractor class or a label outside the detection taxonomy
            ann_id += 1
            audit_anns.append({
                "id": ann_id, "image_id": img_id, "category_id": name_to_id[inst["label"]],
                "bbox": inst["bbox"], "area": inst["bbox"][2] * inst["bbox"][3], "iscrowd": 0,
            })
    audit_coco_dict = {"info": {}, "licenses": [], "images": audit_images,
                        "annotations": audit_anns, "categories": gt["coco"]["categories"]}
    audit_path = AUDIT_DIR / "audit_gt_coco.json"
    with open(audit_path, "w") as f:
        json.dump(audit_coco_dict, f)

    img_ids = [f["image_id"] for f in key["frames"]]
    released_subset = {**gt["coco"], "images": audit_images,
                        "annotations": [a for a in gt["coco"]["annotations"] if a["image_id"] in set(img_ids)]}
    rel_path = AUDIT_DIR / "released_gt_audit_frames.json"
    with open(rel_path, "w") as f:
        json.dump(released_subset, f)

    rows = []
    run_dir = RESULTS / args.run_id
    for gt_label, gt_file in (("released", rel_path), ("independent_audit", audit_path)):
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(str(gt_file))
        for model in args.models:
            det_file = run_dir / f"{model}_detections.json"
            if not det_file.exists():
                continue
            dets = [d for d in json.load(open(det_file)) if d["image_id"] in set(img_ids)]
            if not dets:
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                coco_dt = coco_gt.loadRes(dets)
                ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
                ev.params.imgIds = img_ids
                ev.evaluate(); ev.accumulate(); ev.summarize()
            rows.append({"gt": gt_label, "model": model,
                          "AP": round(ev.stats[0], 4), "AP50": round(ev.stats[1], 4)})

    df = pd.DataFrame(rows).pivot(index="model", columns="gt", values=["AP", "AP50"])
    print("\n=== detector AP on the audit frames, under each label set ===")
    print(df.to_string())
    out = AUDIT_DIR / "audit_scores.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    pc.to_csv(AUDIT_DIR / "audit_agreement_per_class.csv", index=False)
    print(f"\nwrote {out} and audit_agreement_per_class.csv")
    print("\nInterpretation: a disproportionate AP drop for sam3-pcs under the independent "
          "labels would indicate pre-annotation bias; a uniform drop across models "
          "indicates general annotator disagreement instead.")


if __name__ == "__main__":
    main()
