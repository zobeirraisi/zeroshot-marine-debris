#!/usr/bin/env python3
"""Build the Chabahar field-test part of the paper-A release (Zenodo 10.5281/zenodo.23533543).

What paper A R1's data statement promises for the field test, and nothing else:
- hand labels (``field_gt_coco.json``, 1,069 frames, debris + boat boxes, track ids);
- per-frame detections of every method on all field frames, including the three debris-free
  sessions (runs ``field_v1`` and ``field_clean_v1``, gzipped, with their configs);
- the frames of every field session except H1 (port infrastructure in view), with people
  blurred. Only the frames that carry detections (``infer`` in the manifest) are shipped;
- the frame manifest (``field_images.json``: image id -> session, frame index, time) and the
  session catalog.
H1 frames and all original recordings stay on request. The footage is our own (Track A), so no
Pexels/JAMSTEC filtering applies.

Blurring: person boxes from ``field_people_scan.py`` (reviewed by eye), minus false hits listed
in ``people_ignore.json``, plus missed people in ``people_manual.json`` (both optional, in
``data/field_chabahar/``: ``{"file_name": [[x0, y0, x1, y1], ...]}``). Each box is enlarged by
25 % and Gaussian-blurred. Frames without a person are copied byte for byte; blurred frames are
re-encoded (JPEG q95) and listed in ``blurred_frames.csv``. The script refuses to run without the
people scan, and reports any blur box that touches a hand-labeled debris box.

Usage:
    .venv/bin/python scripts/release/make_field_release.py [--outdir release/paper_a_archive/field]
    .venv/bin/python scripts/release/make_field_release.py --skip-frames   # labels + detections only
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIELD = REPO / "data" / "field_chabahar"
RUNS = {"field_v1": REPO / "results/zeroshot_ovod/field_v1",            # debris sessions, 5-frame bursts
        "field_clean_v1": REPO / "results/zeroshot_ovod/field_clean_v1"}  # debris-free sessions, all 6-fps frames
CATALOG = REPO / "data/metadata/field_sessions_chabahar.csv"
WITHHELD_SESSIONS = {"chb_H1"}  # frames on request only (port infrastructure); detections released
GROW = 0.25


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_boxes(path: Path) -> dict[str, list[list[float]]]:
    return json.loads(path.read_text()) if path.exists() else {}


def blur_boxes(img, boxes: list[list[float]]):
    import cv2
    h, w = img.shape[:2]
    for x0, y0, x1, y1 in boxes:
        gx, gy = (x1 - x0) * GROW / 2, (y1 - y0) * GROW / 2
        X0, Y0 = int(max(x0 - gx, 0)), int(max(y0 - gy, 0))
        X1, Y1 = int(min(x1 + gx, w)), int(min(y1 + gy, h))
        if X1 <= X0 or Y1 <= Y0:
            continue
        sigma = max(X1 - X0, Y1 - Y0) / 6 + 2
        img[Y0:Y1, X0:X1] = cv2.GaussianBlur(img[Y0:Y1, X0:X1], (0, 0), sigma)
    return img


def touches(a: list[float], b_xywh: list[float]) -> bool:
    bx0, by0, bw, bh = b_xywh
    return a[0] < bx0 + bw and bx0 < a[2] and a[1] < by0 + bh and by0 < a[3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", type=Path, default=REPO / "release" / "paper_a_archive" / "field")
    ap.add_argument("--skip-frames", action="store_true")
    ap.add_argument("--for-paper-b", action="store_true",
                    help="SeaTrashVid (paper B) release: no zero-shot detections (they belong to paper A's "
                         "own release) and a README that does not mention paper A")
    a = ap.parse_args()
    out = a.outdir
    if out.exists():
        shutil.rmtree(out)
    for sub in ("annotations", "metadata") + (() if a.for_paper_b else ("detections",)):
        (out / sub).mkdir(parents=True)

    manifest = json.loads((FIELD / "field_images.json").read_text())
    shutil.copy2(FIELD / "field_gt_coco.json", out / "annotations" / "field_gt_coco.json")
    shutil.copy2(FIELD / "field_images.json", out / "metadata" / "field_images.json")
    shutil.copy2(CATALOG, out / "metadata" / CATALOG.name)

    for run, src in ({} if a.for_paper_b else RUNS).items():
        dst = out / "detections" / run
        dst.mkdir()
        for f in sorted(src.iterdir()):
            if f.name.endswith("_detections.json"):
                with open(f, "rb") as fi, gzip.open(dst / (f.name + ".gz"), "wb", compresslevel=6) as fo:
                    shutil.copyfileobj(fi, fo)
            elif f.name.endswith(("_config.yaml", "_config.json")) or f.name == "config.yaml":
                shutil.copy2(f, dst / f.name)
        print("detections", run, len(list(dst.iterdir())), "files", flush=True)

    blurred_log = []
    if not a.skip_frames:
        import cv2
        scan_path = FIELD / "people_scan.json"
        if not scan_path.exists():
            raise SystemExit("people_scan.json missing: run field_people_scan.py and review it first")
        people = {k: [b[:4] for b in v] for k, v in json.loads(scan_path.read_text())["frames"].items()}
        for k, bs in load_boxes(FIELD / "people_ignore.json").items():
            people[k] = [b for b in people.get(k, []) if [round(x, 1) for x in b] not in [[round(x, 1) for x in i] for i in bs]]
        for k, bs in load_boxes(FIELD / "people_manual.json").items():
            people.setdefault(k, []).extend(bs)
        gt = json.loads((FIELD / "field_gt_coco.json").read_text())
        gt_by_file: dict[str, list] = {}
        id2file = {im["id"]: im["file_name"] for im in gt["images"]}
        for an in gt["annotations"]:
            gt_by_file.setdefault(id2file[an["image_id"]], []).append(an["bbox"])
        frames = [im for im in manifest["images"] if im["infer"] and im["video"] not in WITHHELD_SESSIONS]
        missing = [im["file_name"] for im in frames if im["file_name"] not in people]
        if missing:
            raise SystemExit(f"{len(missing)} released frames were not scanned for people, e.g. {missing[:3]}")
        for k, im in enumerate(frames, 1):
            src = FIELD / "frames" / im["file_name"]
            dst = out / "frames" / im["file_name"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            boxes = people.get(im["file_name"], [])
            if boxes:
                img = blur_boxes(cv2.imread(str(src)), boxes)
                cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                hit = sum(touches(b, g) for b in boxes for g in gt_by_file.get(im["file_name"], []))
                blurred_log.append({"file_name": im["file_name"], "n_boxes": len(boxes), "touches_hand_box": hit})
            else:
                shutil.copy2(src, dst)
            if k % 2000 == 0:
                print(f"frames {k}/{len(frames)}", flush=True)
        with open(out / "metadata" / "blurred_frames.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file_name", "n_boxes", "touches_hand_box"])
            w.writeheader()
            w.writerows(blurred_log)
        print(f"frames: {len(frames)} copied, {len(blurred_log)} blurred, "
              f"{sum(r['touches_hand_box'] > 0 for r in blurred_log)} blurred frames touch a hand box", flush=True)

    PEOPLE_NOTE = (f"People are blurred in {len(blurred_log)} frames (`metadata/blurred_frames.csv`)." if blurred_log else
                   "A people scan (YOLO11s) of every released frame, with each hit checked by eye, found no person; no frame is blurred.")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    sessions = sorted({im["video"] for im in manifest["images"]})
    if a.for_paper_b:
        readme = f"""# Chabahar field subset of SeaTrashVid

Own staged footage, Tis and Chabahar Bay, Iran, recorded 2026-11-04 (debris sessions A1, A2, A2b, A3, T1)
and 2026-11-07 (debris-free sessions B1, M1, H1). Clean debris items, all retrieved. License: CC BY 4.0.

- `annotations/field_gt_coco.json`: hand boxes (independent annotator, CVAT track mode, one frame
  every 2 s; `track_id` per item and session; `boats` holds boat boxes, which are not targets).
- `metadata/field_images.json`: every frame id -> session, frame index, time in the recording,
  `labeled`, `infer`, `debris_free`.
- `metadata/{CATALOG.name}`: session catalog (site, camera height, sun, sea state, events).
- `frames/<session>/`: 1920 px wide frames for {', '.join(s for s in sessions if s not in WITHHELD_SESSIONS)}: the labeled
  frames, each with the two 6-fps frames before and after it (debris sessions: five consecutive frames, 0.67 s of every 2 s;
  no continuous footage, so tracking can be rerun only from the released F4 detections), and every 6-fps frame (debris-free sessions B1, M1).
  {PEOPLE_NOTE} **H1 frames are not included** (port infrastructure in view); they and the original
  recordings are available on request.

Built by `code/make_field_release.py`. Checksums: `SHA256SUMS`.
"""
    else:
        readme = f"""# Chabahar field test (paper A, Array R1)

Own footage, Tis and Chabahar Bay, Iran, recorded 2026-11-04 (debris sessions A1, A2, A2b, A3, T1)
and 2026-11-07 (debris-free sessions B1, M1, H1). Staged debris items, all retrieved. License: CC BY 4.0.

- `annotations/field_gt_coco.json`: hand boxes (independent annotator, CVAT track mode, one frame
  every 2 s; `track_id` per item; `boats` holds boat boxes, which are not targets).
- `metadata/field_images.json`: every frame id used by the labels and detections -> session, frame
  index, time in the recording, `labeled`, `infer`, `debris_free`.
- `metadata/{CATALOG.name}`: session catalog (site, camera height, sun, sea state, events).
- `detections/field_v1/`: detections on the debris sessions (5-frame 6-fps bursts around each labeled
  frame); `detections/field_clean_v1/`: detections on every 6-fps frame of the debris-free sessions.
  COCO result format (`image_id`, `category_id`, `bbox` xywh in the 1920-px frame, `score`), gzipped.
- `frames/<session>/`: the frames that carry detections, 1920 px wide, for {', '.join(s for s in sessions if s not in WITHHELD_SESSIONS)}.
  {PEOPLE_NOTE} **H1 frames are not included** (port
  infrastructure in view); they and the original recordings are available from the author on request.

Built by `scripts/release/make_field_release.py` at commit {commit}. Checksums: `SHA256SUMS`.
"""
    (out / "README.md").write_text(readme)
    with open(out / "SHA256SUMS", "w") as f:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                f.write(f"{sha256(p)}  {p.relative_to(out)}\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out} ({size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
