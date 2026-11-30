#!/usr/bin/env python3
"""IWHR_AI_Label_Floater_V1 (Sci Data 2025) Pascal-VOC -> COCO converter.

Second external test set for paper A's Array revision (reviewer 2.1: "independent datasets
with different characteristics"). Evaluated zero-shot and class-agnostic only, like FloW-Img:
IWHR has one class, ``floater``, so it is mapped to ``other_trash`` purely to give the
annotations a category id; only the class-agnostic reading is meaningful.

IWHR has no official split and no camera or scene id; its 3,000 images are stills (staged
litter on banks and rocks, handheld photos, and fixed canal cameras), so every image becomes
its own ``video`` (TMC runs without its temporal step). Two grouping units are stored for the
grouped bootstrap, because near-identical shots must be resampled together:

* ``source_group`` = ``iwhr/<VOC folder>/<filename pattern>``: the annotation batch, a coarse,
  conservative unit (few, large groups);
* ``dup_group`` = connected components of near-duplicate images (64-bit pHash Hamming
  distance <= 10, single linkage), a fine unit.

Each image also gets a ``view`` field from its batch, checked by eye on samples of every large
batch: ``close`` = the ``rubbish-*``/``fishing-*`` batches, handheld close-range photos of litter
on banks, rocks and the waterline (2,204 images); ``distant`` = everything else, fixed or
distant cameras over canals and ponds, where floating leaves and algae are also labeled (796).

Usage:
    .venv/bin/python scripts/benchmarks/iwhr_img.py   # -> data/external/IWHR_coco/iwhr_coco.json
"""
from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
IWHR_ROOT = REPO_ROOT / "data" / "external" / "iwhr_floater"
IWHR_COCO = REPO_ROOT / "data" / "external" / "IWHR_coco" / "iwhr_coco.json"
IWHR_CLASS = "floater"
DUP_HAMMING = 10


def _phash(path: str) -> int:
    import imagehash
    from PIL import Image
    im = Image.open(path)
    im.draft("RGB", (320, 180))
    return int(str(imagehash.phash(im.convert("RGB"), hash_size=8)), 16)


def dup_groups(paths: list[str], max_dist: int = DUP_HAMMING) -> list[int]:
    """Connected components of images whose pHash differs in <= max_dist bits."""
    with ProcessPoolExecutor(16) as ex:
        h = np.array(list(ex.map(_phash, paths, chunksize=32)), dtype=np.uint64)
    bits = np.unpackbits(h.view(np.uint8).reshape(len(h), 8), axis=1)
    adj = (bits[:, None, :] != bits[None, :, :]).sum(2) <= max_dist
    lab = -np.ones(len(h), dtype=int)
    k = 0
    for i in range(len(h)):
        if lab[i] >= 0:
            continue
        stack, lab[i] = [i], k
        while stack:
            j = stack.pop()
            for t in np.flatnonzero(adj[j] & (lab < 0)):
                lab[t] = k
                stack.append(t)
        k += 1
    return lab.tolist()


def voc_to_coco(root: Path = IWHR_ROOT) -> dict:
    images, annotations = [], []
    xmls = sorted(root.glob("IWHR_AI_Lable_Floater_V1-package*/Annotations/*.xml"))
    for xml_path in xmls:
        r = ET.parse(xml_path).getroot()
        img_path = xml_path.parent.parent / "JPEGImages" / f"{xml_path.stem}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"{xml_path} has no image {img_path}")
        image_id = int(xml_path.stem)
        w, h = int(r.findtext("size/width")), int(r.findtext("size/height"))
        pattern = re.sub(r"\d+", "#", r.findtext("filename") or "")
        images.append({"id": image_id, "file_name": str(img_path.relative_to(root)), "width": w, "height": h,
                       "video": f"iwhr_{xml_path.stem}", "frame_index": 0,
                       "source_group": f"iwhr/{r.findtext('folder')}/{pattern}",
                       "view": "close" if re.match(r"(rubbish|fishing)-", pattern) else "distant"})
        for o in r.findall("object"):
            if o.findtext("name") != IWHR_CLASS:
                raise ValueError(f"{xml_path.name}: unexpected class {o.findtext('name')!r}")
            b = o.find("bndbox")
            x0, y0, x1, y1 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
            if x1 <= x0 or y1 <= y0:
                continue  # degenerate after clipping; counted in the converter's report
            difficult = (o.findtext("difficult") or "0").strip() == "1"
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                                "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0),
                                "iscrowd": int(difficult)})
    groups = dup_groups([str(root / im["file_name"]) for im in images])
    for im, g in zip(images, groups):
        im["dup_group"] = f"iwhr-dup/{g}"
    return {"info": {"description": "IWHR_AI_Label_Floater_V1 (Sci Data 2025), all 3,000 images"},
            "licenses": [{"id": 1, "name": "see dataset record", "url": "https://doi.org/10.6084/m9.figshare.27376851"}],
            "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": IWHR_CLASS, "supercategory": "floating_waste"}]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=IWHR_ROOT)
    ap.add_argument("--out", type=Path, default=IWHR_COCO)
    args = ap.parse_args()
    coco = voc_to_coco(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(coco))
    n_sg = len({im["source_group"] for im in coco["images"]})
    n_dg = len({im["dup_group"] for im in coco["images"]})
    print(f"{len(coco['images'])} images, {len(coco['annotations'])} boxes, {n_sg} batch groups, "
          f"{n_dg} near-duplicate groups -> {args.out}")


if __name__ == "__main__":
    main()
