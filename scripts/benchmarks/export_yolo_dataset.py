"""Export the train core + eval core to an Ultralytics YOLO dataset layout.

data/yolo_dataset/ (--task detect, default)
    images/{train,val}/<video>__frame_XXXXXX.jpg  (symlinks into data/frames/)
    labels/{train,val}/<video>__frame_XXXXXX.txt   (normalized xywh, class = taxonomy id - 1)
    dataset.yaml

data/yolo_seg_dataset/ (--task segment)
    same layout, but each label line is `class x1 y1 x2 y2 ... xn yn` (normalized flat
    polygon, Ultralytics' YOLO-seg format) instead of a box. Annotations with no polygon
    (box-only, image-mode CVAT shapes) are skipped -- rare in this dataset since the
    SAM3-preannotation path always produces polygons -- and counted so a silent GT-size
    drop doesn't go unnoticed.

val = eval_core (underwater="include", all 30 held-out videos) -- reuses the same
GT already used for the paper-A zero-shot benchmark, so detection/VIS results are
directly comparable to that report.

Usage:
    .venv/bin/python scripts/benchmarks/export_yolo_dataset.py [--outdir data/yolo_dataset]
    .venv/bin/python scripts/benchmarks/export_yolo_dataset.py --task segment
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_eval_core  # noqa: E402
from prepare_train_core import load_train_core  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def export_split(gt: dict, images_dir: Path, labels_dir: Path, name_to_yolo_id: dict[int, int],
                  task: str = "detect") -> tuple[int, int]:
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    anns_by_image: dict[int, list] = {}
    for ann in gt["coco"]["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    n_written = 0
    n_skipped_no_poly = 0
    for im in gt["coco"]["images"]:
        gid = im["id"]
        src = gt["video_frame_paths"][gid]
        if not src.exists():
            continue
        video = im.get("video", "unk")
        dst_name = f"{video}__{Path(im['file_name']).stem}"
        img_dst = images_dir / f"{dst_name}.jpg"
        if not img_dst.exists():
            img_dst.symlink_to(src.resolve())

        w, h = im["width"], im["height"]
        lines = []
        for ann in anns_by_image.get(gid, []):
            cls = name_to_yolo_id[ann["category_id"]]
            if task == "segment":
                seg = ann.get("segmentation") or []
                if not seg or not seg[0]:
                    n_skipped_no_poly += 1
                    continue
                poly = seg[0]
                norm = [f"{(x / w if i % 2 == 0 else x / h):.6f}" for i, x in enumerate(poly)]
                lines.append(f"{cls} " + " ".join(norm))
            else:
                x, y, bw, bh = ann["bbox"]
                cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
                nbw, nbh = bw / w, bh / h
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {nbw:.6f} {nbh:.6f}")
        (labels_dir / f"{dst_name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_written += 1
    return n_written, n_skipped_no_poly


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--task", choices=["detect", "segment"], default="detect")
    args = ap.parse_args()
    outdir = REPO_ROOT / (args.outdir or ("data/yolo_dataset" if args.task == "detect" else "data/yolo_seg_dataset"))
    if outdir.exists():
        shutil.rmtree(outdir)

    train_gt = load_train_core()
    val_gt = load_eval_core(underwater="include")

    # taxonomy category ids are 1-indexed and shared between both loaders (both
    # build `categories` from the same taxonomy_classes() list) -- map to 0-indexed
    # YOLO class ids in taxonomy order.
    classes = train_gt["coco"]["categories"]
    assert [c["id"] for c in classes] == [c["id"] for c in val_gt["coco"]["categories"]], (
        "train/val category id sets diverged -- taxonomy.json changed between prepare scripts?"
    )
    name_to_yolo_id = {c["id"]: i for i, c in enumerate(classes)}
    yolo_names = {i: c["name"] for i, c in enumerate(classes)}

    n_train, skip_train = export_split(train_gt, outdir / "images" / "train", outdir / "labels" / "train",
                                        name_to_yolo_id, args.task)
    n_val, skip_val = export_split(val_gt, outdir / "images" / "val", outdir / "labels" / "val",
                                    name_to_yolo_id, args.task)
    if skip_train or skip_val:
        print(f"[segment] skipped {skip_train} train / {skip_val} val instances with no polygon (box-only shapes)")

    yaml_path = outdir / "dataset.yaml"
    lines = [
        f"path: {outdir}",
        "train: images/train",
        "val: images/val",
        "names:",
    ] + [f"  {i}: {n}" for i, n in yolo_names.items()]
    yaml_path.write_text("\n".join(lines) + "\n")

    meta = {
        "train_videos": train_gt["videos"],
        "val_videos": val_gt["videos"],
        "n_train_images": n_train,
        "n_val_images": n_val,
        "classes": yolo_names,
    }
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"train: {len(train_gt['videos'])} videos, {n_train} images")
    print(f"val:   {len(val_gt['videos'])} videos, {n_val} images")
    print(f"-> {outdir}")


if __name__ == "__main__":
    main()
