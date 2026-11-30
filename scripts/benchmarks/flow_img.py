#!/usr/bin/env python3
"""FloW-Img (Cheng et al., ICCV 2021; CC BY 4.0) Pascal-VOC -> COCO converter.

External test set for the paper-A resubmission: class-agnostic debris detection on
inland-water stills (RESUBMISSION_PLAN.md). Provenance and stats: data/external/README.md.

FloW-Img has one class (``bottle``) and its images are shuffled stills from ~15 source
folders, tens of seconds apart -- no temporal neighbours, so TMC runs without its
temporal step there. Each image becomes its own ``video`` (so no cross-image temporal
links can ever form); the VOC ``<folder>`` is kept as ``source_group`` for the grouped
bootstrap.

Usage:
    .venv/bin/python scripts/benchmarks/flow_img.py            # both splits -> data/external/FloW_IMG_coco/
    .venv/bin/python scripts/benchmarks/flow_img.py --split test
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FLOW_ROOT = REPO_ROOT / "data" / "external" / "FloW_IMG"
FLOW_COCO = REPO_ROOT / "data" / "external" / "FloW_IMG_coco"
SPLITS = ("training", "test")
FLOW_CLASS = "bottle"


def voc_to_coco(split: str, root: Path = FLOW_ROOT) -> dict:
    """One FloW-Img split as a COCO dict with FloW's native single category (id 1).
    Image ids follow the sorted 00000N file stems; annotation ids are 1-based in order."""
    split_dir = root / split
    images, annotations = [], []
    for xml_path in sorted((split_dir / "annotations").glob("*.xml")):
        r = ET.parse(xml_path).getroot()
        img_path = split_dir / "images" / f"{xml_path.stem}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"{xml_path.name} has no image {img_path}")
        image_id = int(xml_path.stem)
        w, h = int(r.findtext("size/width")), int(r.findtext("size/height"))
        images.append({"id": image_id, "file_name": f"{split}/images/{img_path.name}", "width": w, "height": h,
                       "video": f"flow_{split}_{xml_path.stem}", "frame_index": 0,
                       "source_group": f"flow/{r.findtext('folder')}"})
        for o in r.findall("object"):
            name = o.findtext("name")
            if name != FLOW_CLASS:
                raise ValueError(f"{xml_path.name}: unexpected class {name!r}")
            b = o.find("bndbox")
            x0, y0, x1, y1 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            # VOC corners -> COCO xywh, clipped to the image (a few VOC tools write x1 = width)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
            if x1 <= x0 or y1 <= y0:
                raise ValueError(f"{xml_path.name}: degenerate box {x0, y0, x1, y1}")
            difficult = (o.findtext("difficult") or o.findtext("Difficult") or "0").strip() == "1"
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                                "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0),
                                "iscrowd": int(difficult)})
    if not images:
        raise FileNotFoundError(f"no annotations under {split_dir}")
    return {"info": {"description": f"FloW-Img {split} (Cheng et al., ICCV 2021), CC BY 4.0"},
            "licenses": [{"id": 1, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}],
            "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": FLOW_CLASS, "supercategory": "floating_waste"}]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=SPLITS, nargs="+", default=list(SPLITS))
    ap.add_argument("--root", type=Path, default=FLOW_ROOT)
    ap.add_argument("--out-dir", type=Path, default=FLOW_COCO)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.split:
        coco = voc_to_coco(split, args.root)
        out = args.out_dir / f"flow_img_{split}_coco.json"
        out.write_text(json.dumps(coco))
        n_groups = len({im["source_group"] for im in coco["images"]})
        print(f"{split}: {len(coco['images'])} images, {len(coco['annotations'])} boxes, "
              f"{n_groups} source folders -> {out}")


if __name__ == "__main__":
    main()
