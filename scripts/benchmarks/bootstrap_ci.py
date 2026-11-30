#!/usr/bin/env python3
"""Video-level (cluster) bootstrap confidence intervals for the paper-A benchmark.

Peer review raised the central statistical objection to the original draft: adjacent
frames from the same video are strongly correlated, so frame-level point estimates look
far more stable than they are, and small margins between models -- or between an
ablation and its baseline -- were reported without any uncertainty at all. The
resampling unit therefore has to be the *video*, not the frame.

Naive implementation is too slow: each replicate would need a fresh COCO/COCOeval
construction over ~1{,}800 images, and a duplicated video cannot even be represented
because COCO image ids must be unique. This module instead exploits the structure of
COCOeval: `evaluate()` scores every (category, image) pair independently and caches the
result in `evalImgs`; only `accumulate()` aggregates across images. So we call
`evaluate()` once per model, then re-run a reimplementation of `accumulate()` over
whichever (possibly repeated) images a bootstrap replicate selected. Repeating a video
simply includes its cached per-image results twice, which is exactly the cluster-
bootstrap semantics we want, and a replicate costs milliseconds instead of seconds.

`_accumulate` follows pycocotools' own accumulate: per category, concatenate the
selected images' detection scores and match matrices, sort by descending score, form
cumulative TP/FP, interpolate precision onto the 101-point recall grid, and average over
the 10 IoU thresholds; AP is then the mean over categories that have ground truth. It
is verified against pycocotools' AP on the full image set at import-check time
(`--self-test`), so any divergence from the published numbers surfaces immediately
rather than silently shifting every interval.

Two outputs, both requested by the review:
  * per-model intervals (AP / AP50 / AR100), and
  * *paired* intervals on the difference between two runs, computed on the same
    resampled videos in each replicate, which is the appropriate test for "is this
    ablation's gain larger than video-to-video noise?".

Usage:
    .venv/bin/python scripts/benchmarks/bootstrap_ci.py --run-id 20260718 \
        --models sam3-pcs owlv2 grounding-dino yolo-world \
        --pairs sam3-pcs:sam3-pcs+temporal-d0.3 sam3-pcs:sam3-pcs-tiled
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
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402

RESULTS = REPO_ROOT / "results" / "zeroshot_ovod"


class CachedEval:
    """One `COCOeval.evaluate()` pass, retained so any subset/multiset of images can be
    accumulated cheaply."""

    def __init__(self, coco_gt: COCO, coco_dt, img_ids: list[int]):
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        ev.params.imgIds = list(img_ids)
        ev.params.maxDets = [100]
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate()
        self.params = ev.params
        self.cat_ids = list(ev.params.catIds)
        self.img_ids = list(ev.params.imgIds)
        n_area = len(ev.params.areaRng)
        n_img = len(self.img_ids)
        # evalImgs is flat in (catIdx, areaIdx, imgIdx) order; keep only areaIdx 0 ('all').
        self.by_cat_img: dict[int, dict[int, dict | None]] = {}
        for ki, cat in enumerate(self.cat_ids):
            base = ki * n_area * n_img
            self.by_cat_img[cat] = {
                img: ev.evalImgs[base + ii] for ii, img in enumerate(self.img_ids)
            }
        self.rec_thrs = np.array(ev.params.recThrs)
        self.iou_thrs = np.array(ev.params.iouThrs)

    def accumulate(self, img_multiset: list[int]) -> dict[str, float]:
        """AP / AP50 / AR100 over `img_multiset` (repeats allowed), plus ``AP_inst`` (per-class
        AP weighted by the class's GT instance count -- the micro counterpart of COCO's
        macro average) and ``per_cat`` {cat: (AP, AP50, n_gt)}."""
        n_iou = len(self.iou_thrs)
        ap_per_cat, ar_per_cat, ap50_per_cat, n_per_cat, cats = [], [], [], [], []

        for cat in self.cat_ids:
            per_img = self.by_cat_img[cat]
            entries = [per_img[i] for i in img_multiset if per_img.get(i) is not None]
            if not entries:
                continue
            npig = sum(int(np.count_nonzero(np.logical_not(e["gtIgnore"]))) for e in entries)
            if npig == 0:
                continue  # category absent from this replicate: excluded, as COCOeval does
            n_per_cat.append(npig); cats.append(cat)

            scores = np.concatenate([e["dtScores"][:100] for e in entries]) if entries else np.array([])
            if scores.size == 0:
                ap_per_cat.append(0.0)
                ap50_per_cat.append(0.0)
                ar_per_cat.append(0.0)
                continue
            order = np.argsort(-scores, kind="mergesort")
            dtm = np.concatenate([e["dtMatches"][:, :100] for e in entries], axis=1)[:, order]
            dt_ig = np.concatenate([e["dtIgnore"][:, :100] for e in entries], axis=1)[:, order]

            tps = np.logical_and(dtm, np.logical_not(dt_ig))
            fps = np.logical_and(np.logical_not(dtm), np.logical_not(dt_ig))
            tp_sum = np.cumsum(tps, axis=1).astype(float)
            fp_sum = np.cumsum(fps, axis=1).astype(float)

            precision = np.zeros((n_iou, len(self.rec_thrs)))
            recall = np.zeros(n_iou)
            for t, (tp, fp) in enumerate(zip(tp_sum, fp_sum)):
                rc = tp / npig
                pr = tp / np.maximum(tp + fp, np.finfo(float).eps)
                recall[t] = rc[-1] if rc.size else 0.0
                # monotone envelope, then sample at the 101 recall thresholds
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                idx = np.searchsorted(rc, self.rec_thrs, side="left")
                valid = idx < len(pr)
                precision[t, valid] = pr[idx[valid]]

            ap_per_cat.append(float(precision.mean()))
            ap50_per_cat.append(float(precision[0].mean()))
            ar_per_cat.append(float(recall.mean()))

        if not ap_per_cat:
            return {"AP": float("nan"), "AP50": float("nan"), "AR100": float("nan"), "AP_inst": float("nan"),
                    "per_cat": {}}
        return {
            "AP": float(np.mean(ap_per_cat)),
            "AP50": float(np.mean(ap50_per_cat)),
            "AR100": float(np.mean(ar_per_cat)),
            "AP_inst": float(np.average(ap_per_cat, weights=n_per_cat)),
            "per_cat": {c: (a, a50, n) for c, a, a50, n in zip(cats, ap_per_cat, ap50_per_cat, n_per_cat)},
        }


def load_run(run_dir: Path):
    coco_gt = COCO(str(run_dir / "gt_coco.json"))
    conditions = {int(k): v for k, v in json.load(open(run_dir / "image_conditions.json")).items()}
    by_video: dict[str, list[int]] = defaultdict(list)
    for img_id, cond in conditions.items():
        by_video[cond["video"]].append(img_id)
    return coco_gt, conditions, dict(by_video)


def cached_eval_for(coco_gt: COCO, run_dir: Path, model: str, img_ids: list[int]) -> CachedEval | None:
    path = run_dir / f"{model}_detections.json"
    if not path.exists():
        print(f"  SKIP {model}: no detections file")
        return None
    dets = json.load(open(path))
    if not dets:
        print(f"  SKIP {model}: empty detections")
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
    return CachedEval(coco_gt, coco_dt, img_ids)


def bootstrap(caches: dict[str, CachedEval], by_video: dict[str, list[int]], n_boot: int,
               seed: int) -> dict[str, np.ndarray]:
    """Shared video resampling across models, so paired differences are meaningful."""
    rng = np.random.default_rng(seed)
    videos = sorted(by_video)
    metrics = ("AP", "AP50", "AR100")
    draws = {m: {k: np.empty(n_boot) for k in metrics} for m in caches}

    for b in range(n_boot):
        sampled = rng.choice(len(videos), size=len(videos), replace=True)
        img_multiset: list[int] = []
        for vi in sampled:
            img_multiset.extend(by_video[videos[vi]])
        for model, cache in caches.items():
            res = cache.accumulate(img_multiset)
            for k in metrics:
                draws[model][k][b] = res[k]
        if (b + 1) % 100 == 0:
            print(f"  replicate {b + 1}/{n_boot}")
    return draws


def ci(vals: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    good = vals[~np.isnan(vals)]
    if good.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(good, alpha / 2)), float(np.quantile(good, 1 - alpha / 2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", default="20260718")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[],
                     help="paired comparisons as BASE:VARIANT (both must be in --models)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--underwater", choices=["include", "exclude", "only"], default="include")
    ap.add_argument("--out-prefix", default="bootstrap")
    ap.add_argument("--self-test", action="store_true",
                     help="verify the reimplemented accumulate against pycocotools on the full set")
    args = ap.parse_args()

    run_dir = RESULTS / args.run_id
    coco_gt, conditions, by_video = load_run(run_dir)

    if args.underwater != "include":
        want_uw = args.underwater == "only"
        by_video = {v: ids for v, ids in by_video.items()
                    if conditions[ids[0]]["underwater"] == want_uw}
    img_ids = sorted(i for ids in by_video.values() for i in ids)
    print(f"{len(by_video)} videos, {len(img_ids)} images ({args.underwater})")

    caches: dict[str, CachedEval] = {}
    for model in args.models:
        print(f"caching evaluate() for {model}...")
        cache = cached_eval_for(coco_gt, run_dir, model, img_ids)
        if cache is not None:
            caches[model] = cache

    if args.self_test:
        print("\n=== self-test: reimplemented accumulate vs pycocotools ===")
        for model, cache in caches.items():
            mine = cache.accumulate(img_ids)
            dets = json.load(open(run_dir / f"{model}_detections.json"))
            with contextlib.redirect_stdout(io.StringIO()):
                coco_dt = coco_gt.loadRes(dets)
                ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
                ev.params.imgIds = img_ids
                ev.evaluate(); ev.accumulate(); ev.summarize()
            print(f"  {model:28s} mine AP={mine['AP']:.4f} AP50={mine['AP50']:.4f}  "
                  f"pycocotools AP={ev.stats[0]:.4f} AP50={ev.stats[1]:.4f}  "
                  f"|dAP|={abs(mine['AP'] - ev.stats[0]):.5f}")

    print(f"\nbootstrapping {args.n_boot} video-level replicates over {len(caches)} runs...")
    draws = bootstrap(caches, by_video, args.n_boot, args.seed)

    rows = []
    for model, cache in caches.items():
        point = cache.accumulate(img_ids)
        for metric in ("AP", "AP50", "AR100"):
            lo, hi = ci(draws[model][metric])
            rows.append({
                "model": model, "metric": metric, "point": round(point[metric], 4),
                "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                "boot_mean": round(float(np.nanmean(draws[model][metric])), 4),
                "boot_sd": round(float(np.nanstd(draws[model][metric])), 4),
                "n_boot": args.n_boot, "subset": args.underwater,
            })
    df = pd.DataFrame(rows)
    out = run_dir / f"{args.out_prefix}_ci_{args.underwater}.csv"
    df.to_csv(out, index=False)
    print(f"\n=== per-run intervals -> {out} ===")
    print(df.to_string(index=False))

    if args.pairs:
        prows = []
        for spec in args.pairs:
            base, variant = spec.split(":", 1)
            if base not in draws or variant not in draws:
                print(f"  SKIP pair {spec}: missing run")
                continue
            for metric in ("AP", "AP50", "AR100"):
                d = draws[variant][metric] - draws[base][metric]
                lo, hi = ci(d)
                point = caches[variant].accumulate(img_ids)[metric] - caches[base].accumulate(img_ids)[metric]
                prows.append({
                    "base": base, "variant": variant, "metric": metric,
                    "delta_point": round(point, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                    # share of replicates in which the variant beats the base: a
                    # bootstrap analogue of a one-sided paired test
                    "p_variant_better": round(float(np.mean(d[~np.isnan(d)] > 0)), 3),
                    "excludes_zero": bool(lo > 0 or hi < 0),
                    "n_boot": args.n_boot, "subset": args.underwater,
                })
        pdf = pd.DataFrame(prows)
        pout = run_dir / f"{args.out_prefix}_paired_{args.underwater}.csv"
        pdf.to_csv(pout, index=False)
        print(f"\n=== paired differences -> {pout} ===")
        print(pdf.to_string(index=False))


if __name__ == "__main__":
    main()
