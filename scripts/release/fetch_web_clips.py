#!/usr/bin/env python3
"""Rebuild SeaTrashVid web clips from their public sources.

The release ships no web video. For source groups with a known URL (``web/source_manifest.csv``)
this script downloads the source with yt-dlp and cuts each clip back out. The original trim times
were not recorded, so each clip is located by matching perceptual hashes of its frames
(``web/clip_hashes.json``; 64-bit pHashes, not images) against the source, then trimmed with ffmpeg.
The rebuilt clips are re-encoded, so frame content matches but bytes do not. Check ``fetch_report.csv``:
a clip is trustworthy only if ``matched`` is at least ``--min-match`` (default 0.8) of its hashes.

Requirements: yt-dlp, ffmpeg on PATH, ``pip install opencv-python imagehash pillow pandas``.
Respect the platform's terms; use the clips for research under those terms, and credit JAMSTEC for
clips flagged ``jamstec_attribution_required``.

    python fetch_web_clips.py --release-dir <release root> --outdir clips [--groups y8 d_1] [--dry-run]

Also used by the release builder (``hash_clip``) so that both sides hash identically.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HASH_STEP_S = 0.25       # clip frames hashed every 0.25 s
SRC_STEP_S = 0.125       # source frames hashed every 0.125 s
MAX_DIST = 10            # Hamming distance (of 64) for a frame to count as matching


def _phash(frame):
    import imagehash
    from PIL import Image
    import cv2
    return imagehash.phash(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))


def hash_video(path: Path, step_s: float, t0: float = 0.0, t1: float | None = None) -> list[tuple[float, str]]:
    """pHash of frames every ``step_s`` seconds in [t0, t1)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    out, t = [], t0
    end = dur if t1 is None else min(t1, dur)
    while t < end:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            break
        out.append((round(t, 3), str(_phash(fr))))
        t += step_s
    cap.release()
    return out


def hash_clip(path: Path) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.release()
    return {"duration_s": round(dur, 3), "fps": round(fps, 3), "hashes": hash_video(path, HASH_STEP_S)}


def ham(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def locate(clip: dict, src: list[tuple[float, str]]) -> tuple[float, float]:
    """Best start offset (s) of the clip in the source and the fraction of clip hashes matched."""
    ref = clip["hashes"]
    best, best_frac = 0.0, -1.0
    for s_t, s_h in src:
        # candidate start: where the clip's first hash matches the source
        if ham(ref[0][1], s_h) > MAX_DIST + 4:
            continue
        hit = 0
        for t, h in ref:
            # nearest sampled source frame to s_t + t
            k = int(round((s_t + t) / SRC_STEP_S))
            if 0 <= k < len(src) and ham(h, src[k][1]) <= MAX_DIST:
                hit += 1
        frac = hit / len(ref)
        if frac > best_frac:
            best, best_frac = s_t, frac
    return best, max(best_frac, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release-dir", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, default=Path("clips"))
    ap.add_argument("--workdir", type=Path, default=Path("sources"))
    ap.add_argument("--groups", nargs="*", help="only these source groups")
    ap.add_argument("--min-match", type=float, default=0.8)
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.release_dir / "web" / "source_manifest.csv")))
    hashes = json.loads((a.release_dir / "web" / "clip_hashes.json").read_text())
    todo: dict[str, list[dict]] = {}
    for r in rows:
        if r["source_url"] and (not a.groups or r["source_group"] in a.groups):
            todo.setdefault(r["source_url"], []).append(r)
    print(f"{sum(len(v) for v in todo.values())} clips from {len(todo)} source URLs")
    if a.dry_run:
        for url, rs in todo.items():
            print(url, [r["clip"] for r in rs])
        return
    a.outdir.mkdir(parents=True, exist_ok=True)
    a.workdir.mkdir(parents=True, exist_ok=True)
    report = []
    for i, (url, rs) in enumerate(todo.items()):
        src_path = a.workdir / f"src{i}.mp4"
        if not src_path.exists():
            r = subprocess.run(["yt-dlp", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b", "--merge-output-format", "mp4", "--no-progress",
                                "-o", str(src_path), url])
            if r.returncode != 0 or not src_path.exists():
                print(f"  download failed: {url}", file=sys.stderr)
                report += [{"clip": c["clip"], "url": url, "status": "download_failed"} for c in rs]
                continue
        src = hash_video(src_path, SRC_STEP_S)
        for c in rs:
            h = hashes.get(c["clip"])
            if not h:
                report.append({"clip": c["clip"], "url": url, "status": "no_hashes"})
                continue
            start, frac = locate(h, src)
            ok = frac >= a.min_match
            if ok:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(src_path),
                                "-t", f"{h['duration_s']:.3f}", "-r", f"{h['fps']:.3f}", "-an",
                                "-c:v", "libx264", "-crf", "16", str(a.outdir / c["clip"])], check=True)
            report.append({"clip": c["clip"], "url": url, "start_s": round(start, 3), "matched": round(frac, 2),
                           "status": "ok" if ok else "low_match"})
            print(f"  {c['clip']}: start {start:.2f}s, matched {frac:.2f} -> {'ok' if ok else 'LOW MATCH, not written'}")
    keys = ["clip", "url", "start_s", "matched", "status"]
    with open(a.outdir / "fetch_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(report)


if __name__ == "__main__":
    main()
