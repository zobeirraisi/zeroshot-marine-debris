#!/usr/bin/env python3
"""Temporal detection ensembling ablation (PLAN.md W4-5, Gate G3 -- the "simple fix"
direction picked after three straight negative tiling results, CLAUDE.md Session Log
2026-07-19).

Seq-NMS-style rescoring (Han et al., "Seq-NMS for Video Object Detection", arXiv:1602.08465):
within a video, link detections of the same class across *adjacent* frames whenever
their IoU clears a threshold, and rescore each detection to the mean score of its best
temporal chain. The hypothesis this tests: a real trash object should be detected on
more than one consecutive frame, so a genuine detection's score should rise toward its
neighbors' average, while a one-off spurious detection (the foam/glare/vignetting false
positives documented in REPORT.md SS5) has no chain to join and keeps -- or, with
--isolated-damping, has reduced -- its original score. Since COCOeval ranks detections
globally by score, this only needs to *reorder* confidence, not add or remove boxes, so
it is a pure postprocessing step over each model's already-computed per-frame
detections (no re-inference, no GPU time).

Implementation note: the original Seq-NMS paper greedily extracts the single best chain,
removes it from the graph, and repeats -- O(n) per extraction, O(n) extractions, O(n^2)
total. That is intractable here: a few (video, class) groups have 10-20k+ detections
(SAM3-PCS's documented foam/glare over-firing pathology, CLAUDE.md Session Log
2026-07-18), and a real run of the greedy version was killed after minutes with no
group finished. Instead this does one forward DP pass per group (dp_score[i] = own
score + best matching predecessor's dp_score in frame-1, dp_len[i] the matching chain
length) and rescales each detection to dp_score[i] / dp_len[i] -- its own best chain's
running mean, no backtracking or removal needed since dp_score already accumulates the
sum. This drops strict mutual exclusivity between chains (a node can be the shared tail
of more than one upstream node's path) but preserves the core signal -- isolated
(dp_len == 1) detections are untouched (or damped), temporally consistent ones are
rescaled toward their chain's mean -- at O(n * frame-local fan-in), tractable at this
dataset's detection volumes.

This only re-links immediately adjacent frame_index values (diff == 1) -- our eval-core
frames are dense/consecutive per video (frame_000000, frame_000001, ...), not the
sparse every-5th/10th-frame keyframes used for annotation, so true frame-to-frame
adjacency is available exactly as the original Seq-NMS design assumes.

Usage:
    .venv/bin/python scripts/benchmarks/temporal_ensemble.py --run-id 20260718 --model sam3-pcs
    .venv/bin/python scripts/benchmarks/temporal_ensemble.py --run-id 20260718 --model yolo-world \
        --iou-thresh 0.5 --isolated-damping 0.7
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results" / "zeroshot_ovod"


def _iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def seq_nms_rescore(dets: list[dict], img_meta: dict[int, tuple[str, int]],
                     iou_thresh: float = 0.5, min_seq_len: int = 2,
                     isolated_damping: float = 1.0) -> tuple[list[dict], dict]:
    """Rescore `dets` (list of COCO-results dicts with image_id/category_id/bbox/score)
    via a single forward-DP pass per (video, category_id) group: each detection's new
    score is its own best temporal chain's running mean (dp_score/dp_len), where a
    chain links detections of the same class across adjacent frames whenever IoU clears
    `iou_thresh`. Detections with no matching predecessor/successor (dp_len == 1,
    genuinely isolated single-frame detections) keep their original score, scaled by
    `isolated_damping` (1.0 = no change). Returns a new list; input is not mutated."""
    by_group: dict[tuple[str, int], list[tuple[int, int, list[float], float]]] = defaultdict(list)
    for idx, d in enumerate(dets):
        video, frame_index = img_meta[d["image_id"]]
        by_group[(video, d["category_id"])].append((idx, frame_index, d["bbox"], d["score"]))

    new_scores = [d["score"] for d in dets]
    chain_lengths = []

    for (_video, _cat), items in by_group.items():
        frame_to_entries: dict[int, list[int]] = defaultdict(list)
        for i, (_idx, fi, _bbox, _score) in enumerate(items):
            frame_to_entries[fi].append(i)
        frames_sorted = sorted(frame_to_entries)

        dp_score = [0.0] * len(items)
        dp_len = [1] * len(items)
        for fi in frames_sorted:
            prev_entries = frame_to_entries.get(fi - 1, [])
            for i in frame_to_entries[fi]:
                _idx, _fi, bbox, score = items[i]
                best_val, best_len = score, 1
                for j in prev_entries:
                    if _iou_xywh(bbox, items[j][2]) >= iou_thresh:
                        val = dp_score[j] + score
                        if val > best_val:
                            best_val, best_len = val, dp_len[j] + 1
                dp_score[i], dp_len[i] = best_val, best_len

        for i, (idx, _fi, _bbox, _score) in enumerate(items):
            if dp_len[i] >= min_seq_len:
                new_scores[idx] = dp_score[i] / dp_len[i]
                chain_lengths.append(dp_len[i])

    n_chained_dets = len(chain_lengths)
    if isolated_damping != 1.0:
        for i, d in enumerate(dets):
            if new_scores[i] == d["score"]:  # untouched -> dp_len == 1, genuinely isolated
                new_scores[i] = d["score"] * isolated_damping

    out = [{**d, "score": new_scores[i]} for i, d in enumerate(dets)]
    stats = {
        "n_dets": len(dets),
        "n_chained_dets": n_chained_dets,
        "n_isolated_dets": len(dets) - n_chained_dets,
        "mean_chain_len": (sum(chain_lengths) / len(chain_lengths)) if chain_lengths else 0.0,
        "max_chain_len": max(chain_lengths) if chain_lengths else 0,
    }
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True, help="existing run dir under results/zeroshot_ovod/ with gt_coco.json + <model>_detections.json")
    ap.add_argument("--model", required=True, help="base model name (e.g. sam3-pcs, yolo-world) -- reads <model>_detections.json")
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--min-seq-len", type=int, default=2)
    ap.add_argument("--isolated-damping", type=float, default=1.0,
                     help="score multiplier applied to detections with no temporal chain (1.0 = no change)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    run_dir = RESULTS / args.run_id
    suffix = "+temporal" if args.isolated_damping == 1.0 else f"+temporal-d{args.isolated_damping}"
    # The linking IoU and minimum chain length were fixed at their defaults for the
    # original ablation, so they were never encoded here; a sensitivity sweep needs them
    # in the filename or every variant overwrites the same output.
    if args.iou_thresh != 0.5:
        suffix += f"-iou{args.iou_thresh:g}"
    if args.min_seq_len != 2:
        suffix += f"-L{args.min_seq_len}"
    out_name = f"{args.model}{suffix}"
    out_path = run_dir / f"{out_name}_detections.json"
    if out_path.exists() and not args.force:
        print(f"skip {out_name}: {out_path} already exists (use --force to rerun)")
        return

    gt = json.load(open(run_dir / "gt_coco.json"))
    img_meta = {im["id"]: (im["video"], im["frame_index"]) for im in gt["images"]}
    dets = json.load(open(run_dir / f"{args.model}_detections.json"))

    print(f"=== {out_name}: rescoring {len(dets)} detections (iou>={args.iou_thresh}, "
          f"min_seq_len={args.min_seq_len}, isolated_damping={args.isolated_damping}) ===")
    t0 = time.time()
    out, stats = seq_nms_rescore(dets, img_meta, args.iou_thresh, args.min_seq_len, args.isolated_damping)
    elapsed = time.time() - t0
    print(f"  {stats['n_chained_dets']}/{stats['n_dets']} dets chained "
          f"({stats['n_isolated_dets']} isolated), mean chain len {stats['mean_chain_len']:.2f}, "
          f"max {stats['max_chain_len']} -- {elapsed:.1f}s")

    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"wrote {len(out)} detections -> {out_path}")

    import subprocess

    import yaml
    def git_hash() -> str:
        try:
            return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                                   capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return "unknown"

    config = {
        "run_id": args.run_id, "git_hash": git_hash(), "base_model": args.model,
        "method": "seq_nms_temporal_ensemble", "iou_thresh": args.iou_thresh,
        "min_seq_len": args.min_seq_len, "isolated_damping": args.isolated_damping,
        **stats,
    }
    with open(run_dir / f"{out_name}_config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)


if __name__ == "__main__":
    main()
