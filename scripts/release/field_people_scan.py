#!/usr/bin/env python3
"""Find people in the Chabahar field frames that will be released, so they can be blurred.

Paper A R1's data statement releases the frames of every field session except H1 "with people
blurred". This script runs a COCO person detector (Ultralytics YOLO11s, class 0) on every frame
the release will hold -- the frames with detections (``infer`` in ``field_images.json``) of the
released sessions -- and writes one JSON with the person boxes per frame. A low threshold is used
on purpose: a false person box only blurs a patch of sea, a missed one leaks a person. The output
is reviewed by eye (``--sheet`` writes a contact sheet of every hit) before
``make_field_release.py`` uses it; boxes the detector misses go in ``people_manual.json``.

CPU by default (the local GPU queue needs Zobeir's go). Runs ~10k frames in a few hours.

Usage:
    .venv/bin/python scripts/release/field_people_scan.py [--device cpu] [--conf 0.10]
    .venv/bin/python scripts/release/field_people_scan.py --sheet   # contact sheet of hits only
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIELD = REPO / "data" / "field_chabahar"
RELEASED_SESSIONS = ["chb_A1", "chb_A2", "chb_A2b", "chb_A3", "chb_T1", "chb_B1", "chb_M1"]  # not chb_H1


def released_frames(manifest: Path) -> list[dict]:
    """Frames of the released sessions that carry detections in the release."""
    images = json.loads(manifest.read_text())["images"]
    return [im for im in images if im["video"] in RELEASED_SESSIONS and im["infer"]]


def scan(frames: list[dict], out: Path, model_path: str, conf: float, imgsz: int, device: str) -> None:
    from ultralytics import YOLO
    model = YOLO(model_path)
    done: dict[str, list] = json.loads(out.read_text())["frames"] if out.exists() else {}
    todo = [im for im in frames if im["file_name"] not in done]
    print(f"{len(frames)} frames, {len(done)} done, {len(todo)} to scan", flush=True)
    t0 = time.time()
    for k, im in enumerate(todo, 1):
        r = model.predict(str(FIELD / "frames" / im["file_name"]), classes=[0], conf=conf, imgsz=imgsz,
                          device=device, verbose=False)[0]
        done[im["file_name"]] = [[round(v, 1) for v in b] + [round(float(c), 3)]
                                 for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        if k % 200 == 0 or k == len(todo):
            meta = {"model": model_path, "conf": conf, "imgsz": imgsz, "class": "person (COCO 0)",
                    "box": "x0, y0, x1, y1, conf in the 1920-px frame", "sessions": RELEASED_SESSIONS}
            out.write_text(json.dumps({"_meta": meta, "frames": done}))
            rate = k / (time.time() - t0)
            print(f"{k}/{len(todo)}  {rate:.2f} f/s  hits so far {sum(bool(v) for v in done.values())}", flush=True)


def sheet(out: Path, dest: Path, tile: int = 480) -> None:
    """Contact sheet: every frame with a person box, box drawn, crop around the box."""
    import cv2
    import numpy as np
    data = json.loads(out.read_text())["frames"]
    hits = [(f, b) for f, bs in sorted(data.items()) for b in bs]
    print(f"{len(hits)} person boxes on {sum(bool(v) for v in data.values())} frames")
    tiles = []
    for f, b in hits:
        img = cv2.imread(str(FIELD / "frames" / f))
        x0, y0, x1, y1, c = b
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0, 80) * 1.5
        X0, Y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
        crop = img[Y0:int(min(cy + half, img.shape[0])), X0:int(min(cx + half, img.shape[1]))].copy()
        cv2.rectangle(crop, (int(x0 - X0), int(y0 - Y0)), (int(x1 - X0), int(y1 - Y0)), (0, 0, 255), 2)
        crop = cv2.resize(crop, (tile, tile))
        cv2.putText(crop, f"{f} {c:.2f}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(crop)
    dest.mkdir(parents=True, exist_ok=True)
    for p in range(0, len(tiles), 48):
        page = tiles[p:p + 48] + [np.zeros((tile, tile, 3), np.uint8)] * (-len(tiles[p:p + 48]) % 8)
        rows = [np.hstack(page[i:i + 8]) for i in range(0, len(page), 8)]
        cv2.imwrite(str(dest / f"people_sheet_{p // 48:03d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=FIELD / "field_images.json")
    ap.add_argument("--out", type=Path, default=FIELD / "people_scan.json")
    ap.add_argument("--model", default=str(REPO / "yolo11s.pt"))
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sheet", action="store_true", help="only write the contact sheet of the hits")
    ap.add_argument("--sheet-dir", type=Path, default=REPO / "results" / "release_checks" / "field_people")
    a = ap.parse_args()
    if a.sheet:
        sheet(a.out, a.sheet_dir)
    else:
        scan(released_frames(a.manifest), a.out, a.model, a.conf, a.imgsz, a.device)


if __name__ == "__main__":
    main()
