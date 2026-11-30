#!/usr/bin/env python3
"""Video-disjoint selection protocol and sensitivity sweep for temporal rescoring.

The original temporal-ensembling result had the defect the peer review identified most
sharply: the isolated-detection damping factor was chosen by sweeping a grid directly
against the same 30 videos the improvement was then reported on, with no held-out data,
so the headline "+10.2% AP" was a selection-set number rather than an estimate of
generalization. Two further gaps were raised alongside it -- the method's linking IoU
and minimum chain length were never specified or varied, and the gain was demonstrated
on one detector only.

This script closes all three:

1. It partitions the evaluation core's videos into disjoint *selection* and *test*
   sets, stratified by surface/underwater viewpoint so both halves span the scope split
   the paper reports on, with a fixed seed recorded in the output.
2. It sweeps the full hyperparameter grid (isolated-damping x linking IoU x minimum
   chain length) scoring **only on the selection videos**, picks the argmax there, and
   then reports that single configuration on the untouched test videos.
3. It runs the whole procedure for any detector, so the generality question ("does this
   help anything other than SAM3-PCS?") is answered by the same protocol rather than a
   separate ad-hoc run.

The test-set number is accompanied by a paired video-level bootstrap interval on the
difference from the untouched baseline (bootstrap_ci.CachedEval), because with only
half the core held out the relevant question is whether the gain survives video-to-video
variation at that sample size.

Usage:
    .venv/bin/python scripts/benchmarks/temporal_protocol.py --run-id 20260718 \
        --models sam3-pcs owlv2 grounding-dino
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_ci import CachedEval, ci  # noqa: E402
from common import REPO_ROOT  # noqa: E402
from temporal_ensemble import seq_nms_rescore  # noqa: E402

RESULTS = REPO_ROOT / "results" / "zeroshot_ovod"

DAMPINGS = [1.0, 0.7, 0.5, 0.3, 0.1, 0.0]
IOUS = [0.3, 0.5, 0.7]
MIN_LENS = [2, 3]


def split_videos(videos_by_underwater: dict[str, bool], seed: int) -> tuple[set[str], set[str]]:
    """Stratified video-disjoint halves: sample within the surface and underwater groups
    separately so neither side of the split is accidentally all one viewpoint (with only
    30 videos an unstratified draw can easily land 8/2)."""
    rng = np.random.default_rng(seed)
    selection: set[str] = set()
    test: set[str] = set()
    for want_uw in (False, True):
        group = sorted(v for v, uw in videos_by_underwater.items() if uw == want_uw)
        perm = rng.permutation(len(group))
        n_sel = len(group) // 2
        selection.update(group[i] for i in perm[:n_sel])
        test.update(group[i] for i in perm[n_sel:])
    return selection, test


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", default="20260718")
    ap.add_argument("--models", nargs="+", default=["sam3-pcs"])
    ap.add_argument("--seed", type=int, default=17, help="video-split seed, recorded in the output")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--metric", default="AP", choices=["AP", "AP50"], help="selection criterion")
    args = ap.parse_args()

    run_dir = RESULTS / args.run_id
    coco_gt = COCO(str(run_dir / "gt_coco.json"))
    gt_raw = json.load(open(run_dir / "gt_coco.json"))
    conditions = {int(k): v for k, v in json.load(open(run_dir / "image_conditions.json")).items()}
    img_meta = {im["id"]: (im["video"], im["frame_index"]) for im in gt_raw["images"]}

    by_video: dict[str, list[int]] = defaultdict(list)
    uw_by_video: dict[str, bool] = {}
    for img_id, cond in conditions.items():
        by_video[cond["video"]].append(img_id)
        uw_by_video[cond["video"]] = bool(cond["underwater"])

    sel_videos, test_videos = split_videos(uw_by_video, args.seed)
    sel_imgs = sorted(i for v in sel_videos for i in by_video[v])
    test_imgs = sorted(i for v in test_videos for i in by_video[v])
    print(f"selection: {len(sel_videos)} videos / {len(sel_imgs)} frames "
          f"({sum(uw_by_video[v] for v in sel_videos)} underwater)")
    print(f"test:      {len(test_videos)} videos / {len(test_imgs)} frames "
          f"({sum(uw_by_video[v] for v in test_videos)} underwater)\n")

    def evaluate(dets: list[dict], img_ids: list[int]) -> dict[str, float]:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes([dict(d) for d in dets])
        return CachedEval(coco_gt, coco_dt, img_ids).accumulate(img_ids)

    sweep_rows, summary_rows, paired_rows = [], [], []

    for model in args.models:
        det_path = run_dir / f"{model}_detections.json"
        if not det_path.exists():
            print(f"SKIP {model}: no detections")
            continue
        base_dets = json.load(open(det_path))
        if not base_dets:
            print(f"SKIP {model}: empty detections")
            continue
        print(f"=== {model}: {len(base_dets)} detections ===")

        base_sel = evaluate(base_dets, sel_imgs)
        base_test = evaluate(base_dets, test_imgs)
        print(f"  baseline  selection {args.metric}={base_sel[args.metric]:.4f}  "
              f"test {args.metric}={base_test[args.metric]:.4f}")

        best = None
        for iou in IOUS:
            for min_len in MIN_LENS:
                # chains depend only on (iou, min_len); damping is applied to the same
                # chain structure, so rescore once per chain configuration and vary
                # damping inside rather than redoing the DP pass for every cell.
                for damping in DAMPINGS:
                    rescored, stats = seq_nms_rescore(base_dets, img_meta, iou, min_len, damping)
                    sel = evaluate(rescored, sel_imgs)
                    row = {
                        "model": model, "iou": iou, "min_seq_len": min_len, "damping": damping,
                        "sel_AP": round(sel["AP"], 4), "sel_AP50": round(sel["AP50"], 4),
                        "sel_AR100": round(sel["AR100"], 4),
                        "sel_AP_delta": round(sel["AP"] - base_sel["AP"], 4),
                        "n_chained": stats["n_chained_dets"], "n_isolated": stats["n_isolated_dets"],
                        "mean_chain_len": round(stats["mean_chain_len"], 2),
                    }
                    sweep_rows.append(row)
                    if best is None or sel[args.metric] > best[0]:
                        best = (sel[args.metric], iou, min_len, damping, rescored)
                print(f"  swept iou={iou} L={min_len}")

        _, b_iou, b_len, b_damp, best_dets = best
        test = evaluate(best_dets, test_imgs)
        print(f"  selected on selection set: iou={b_iou}, min_seq_len={b_len}, damping={b_damp}")
        print(f"  -> TEST {args.metric}: baseline {base_test[args.metric]:.4f} "
              f"-> {test[args.metric]:.4f} "
              f"({100 * (test[args.metric] - base_test[args.metric]) / max(base_test[args.metric], 1e-9):+.1f}%)")

        summary_rows.append({
            "model": model, "sel_iou": b_iou, "sel_min_seq_len": b_len, "sel_damping": b_damp,
            "selection_metric": args.metric, "seed": args.seed,
            "n_sel_videos": len(sel_videos), "n_test_videos": len(test_videos),
            "base_test_AP": round(base_test["AP"], 4), "temporal_test_AP": round(test["AP"], 4),
            "test_AP_delta": round(test["AP"] - base_test["AP"], 4),
            "test_AP_rel_pct": round(100 * (test["AP"] - base_test["AP"]) / max(base_test["AP"], 1e-9), 1),
            "base_test_AP50": round(base_test["AP50"], 4), "temporal_test_AP50": round(test["AP50"], 4),
            "base_test_AR100": round(base_test["AR100"], 4), "temporal_test_AR100": round(test["AR100"], 4),
            "base_sel_AP": round(base_sel["AP"], 4), "temporal_sel_AP": round(best[0], 4),
        })

        # Paired video-level bootstrap on the test half only.
        with contextlib.redirect_stdout(io.StringIO()):
            dt_base = coco_gt.loadRes([dict(d) for d in base_dets])
            dt_temp = coco_gt.loadRes([dict(d) for d in best_dets])
        cache_base = CachedEval(coco_gt, dt_base, test_imgs)
        cache_temp = CachedEval(coco_gt, dt_temp, test_imgs)
        rng = np.random.default_rng(args.seed)
        tv = sorted(test_videos)
        deltas = {m: np.empty(args.n_boot) for m in ("AP", "AP50", "AR100")}
        for b in range(args.n_boot):
            pick = rng.choice(len(tv), size=len(tv), replace=True)
            multiset = [i for vi in pick for i in by_video[tv[vi]]]
            rb = cache_base.accumulate(multiset)
            rt = cache_temp.accumulate(multiset)
            for m in deltas:
                deltas[m][b] = rt[m] - rb[m]
        for m in ("AP", "AP50", "AR100"):
            lo, hi = ci(deltas[m])
            paired_rows.append({
                "model": model, "metric": m,
                "delta_point": round(test[m] - base_test[m], 4),
                "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                "p_temporal_better": round(float(np.mean(deltas[m][~np.isnan(deltas[m])] > 0)), 3),
                "excludes_zero": bool(lo > 0 or hi < 0), "n_boot": args.n_boot,
                "split": "test", "seed": args.seed,
            })
        print()

    pd.DataFrame(sweep_rows).to_csv(run_dir / "temporal_sweep_selection.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(run_dir / "temporal_devtest_summary.csv", index=False)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(run_dir / "temporal_devtest_paired.csv", index=False)

    split_record = {
        "seed": args.seed, "selection_videos": sorted(sel_videos), "test_videos": sorted(test_videos),
        "stratified_by": "underwater viewpoint", "selection_metric": args.metric,
        "grid": {"damping": DAMPINGS, "iou": IOUS, "min_seq_len": MIN_LENS},
    }
    with open(run_dir / "temporal_devtest_split.json", "w") as f:
        json.dump(split_record, f, indent=2)

    print("=== held-out summary ===")
    print(summary.to_string(index=False))
    print("\n=== paired bootstrap on the test half ===")
    print(paired.to_string(index=False))
    print(f"\nwrote temporal_sweep_selection.csv / temporal_devtest_summary.csv / "
          f"temporal_devtest_paired.csv / temporal_devtest_split.json -> {run_dir}")


if __name__ == "__main__":
    main()
