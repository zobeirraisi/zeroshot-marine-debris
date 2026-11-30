"""Recall versus false-alarm rate, threshold-free (Array R1.5), CPU only.

For each method, sweep the score threshold over a dense grid and record, on one subset,
class-agnostic recall (IoU 0.5), object-track recall, and false-alarm events per minute and
per 100 frames (same event linking as ops_metrics.py). From the curve, report the recall each
method reaches at fixed false-alarm budgets. No threshold is chosen on any labels: the budget
is the operating constraint, and every method is read at the same budget.

Every count is kept per source group, so a paired source-group bootstrap re-reads every
method's curve on the same resampled groups and gives a 95% interval on the recall
difference to ``--ref`` at each budget.

The grid is the union of 100 score quantiles over the whole range and 300 quantiles packed
into the top 5% of scores (log-spaced), where the low false-alarm budgets are reached.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ops_metrics import link_tracklets, match, nms_agnostic  # noqa: E402
from r1_extra_metrics import subsets_of  # noqa: E402
from common import annotated_fps  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def grid(score: np.ndarray) -> np.ndarray:
    if not len(score):
        return np.array([])
    q = np.concatenate([np.linspace(0, 0.995, 100), 1 - np.logspace(np.log10(0.05), -4.5, 300)])
    return np.unique(np.quantile(score, np.clip(q, 0, 1)))


def curve(gt, dets, ids, frame_of_img, seconds_of_img, grp):
    """Per-threshold, per-group counts: tp, gt, matched tracks, all tracks, events, minutes, frames."""
    sel = set(ids)
    d = nms_agnostic([x for x in dets if x["image_id"] in sel])
    gsub = {"annotations": [a for a in gt["annotations"] if a["image_id"] in sel]}
    vo = {i: v for i, (v, _) in frame_of_img.items()}
    img, score, tp, box, ckey, mtrk, n_gt_img, all_tracks = match(gsub, d, False, video_of=vo)
    groups = sorted({grp[i] for i in ids})
    gi = {g: k for k, g in enumerate(groups)}
    G = len(groups)
    vid_group = {vo[i]: grp[i] for i in ids}
    gt_g, min_g, frm_g, trk_g = np.zeros(G), np.zeros(G), np.zeros(G), np.zeros(G)
    for i in ids:
        gt_g[gi[grp[i]]] += n_gt_img[i]
        min_g[gi[grp[i]]] += seconds_of_img[i] / 60
        frm_g[gi[grp[i]]] += 1
    for v, _ in all_tracks:
        trk_g[gi[vid_group[v]]] += 1
    det_g = np.array([gi[grp[i]] for i in img], dtype=int)
    thr = grid(score)
    T = len(thr)
    tp_c, mt_c, ev_c = np.zeros((T, G)), np.zeros((T, G)), np.zeros((T, G))
    for t, th in enumerate(thr):
        keep = score >= th
        np.add.at(tp_c[t], det_g[keep & tp], 1)
        seen = defaultdict(set)
        for r in np.flatnonzero(keep & tp):
            seen[det_g[r]].add(mtrk[r])
        for g, s in seen.items():
            mt_c[t, g] = len(s)
        for members in link_tracklets(np.flatnonzero(keep & ~tp), img, box, ckey, frame_of_img):
            ev_c[t, det_g[members[0]]] += 1
    return dict(thr=thr, groups=groups, tp=tp_c, mt=mt_c, ev=ev_c, gt=gt_g, trk=trk_g, minutes=min_g, frames=frm_g)


def read(c: dict, w: np.ndarray) -> pd.DataFrame:
    """Curve under group weights w (1 = original sample, bootstrap counts otherwise)."""
    ev = c["ev"] @ w
    return pd.DataFrame({"thr": c["thr"], "recall": (c["tp"] @ w) / max(c["gt"] @ w, 1),
                         "track_recall": (c["mt"] @ w) / max(c["trk"] @ w, 1),
                         "FA_per_min": ev / max(c["minutes"] @ w, 1e-9),
                         "FA_per_100_frames": 100 * ev / max(c["frames"] @ w, 1)})


def at_budget(df: pd.DataFrame, budget: float, col: str = "recall") -> float:
    ok = df[df.FA_per_min <= budget]
    return float(ok[col].max()) if len(ok) else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, default=REPO / "results/zeroshot_ovod/pool_v1")
    ap.add_argument("--methods", nargs="+", required=True, help="name or name=path/to/detections.json")
    ap.add_argument("--subsets", default="heldout,heldout-surface,heldout-underwater,devcore")
    ap.add_argument("--budgets", default="25,50,100,200,400")
    ap.add_argument("--ref", default=None, help="method for paired bootstrap differences")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-prefix", type=Path, required=True)
    args = ap.parse_args()

    gt = json.loads((args.run_dir / "gt_coco.json").read_text())
    cond = json.loads((args.run_dir / "image_conditions.json").read_text())
    cat = pd.read_csv(REPO / "data/metadata/video_catalog.csv")
    stem = lambda f: re.sub(r" \(\d+\)$", "", Path(f).stem)  # noqa: E731
    fps = {stem(f): float(x) for f, x in zip(cat["filename"], cat["fps"])}
    # annotated frames are sampled at ~6 fps (extract_frames.py), not at the native rate
    seconds_of_img = {im["id"]: 1.0 / annotated_fps(fps.get(im["video"], 30.0)) for im in gt["images"]}
    frame_of_img = {im["id"]: (im["video"], im["frame_index"]) for im in gt["images"]}
    subsets, grp = subsets_of(gt, cond)
    budgets = [float(b) for b in args.budgets.split(",")]
    curves_out, summary = [], []
    store: dict[str, dict[str, dict]] = defaultdict(dict)
    for spec in args.methods:
        name, _, path = spec.partition("=")
        dets = json.loads((Path(path) if path else args.run_dir / f"{name}_detections.json").read_text())
        for s in args.subsets.split(","):
            c = curve(gt, dets, subsets[s], frame_of_img, seconds_of_img, grp)
            store[s][name] = c
            df = read(c, np.ones(len(c["groups"])))
            curves_out.append(df.assign(method=name, subset=s))
            summary.append({"method": name, "subset": s,
                            **{f"R@FA<={int(b)}/min": round(at_budget(df, b), 3) for b in budgets},
                            **{f"TR@FA<={int(b)}/min": round(at_budget(df, b, "track_recall"), 3) for b in budgets}})
        print("done", name, flush=True)
    res = pd.DataFrame(summary)
    if args.ref:
        rng = np.random.default_rng(args.seed)
        rows = []
        for s, cs in store.items():
            G = len(cs[args.ref]["groups"])
            boots = {m: {b: np.empty(args.n_boot) for b in budgets} for m in cs}
            for k in range(args.n_boot):
                w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
                for m, c in cs.items():
                    df = read(c, w)
                    for b in budgets:
                        boots[m][b][k] = at_budget(df, b)
            for m in cs:
                for b in budgets:
                    d = boots[m][b] - boots[args.ref][b]
                    rows.append({"method": m, "subset": s, "budget": b, "ref": args.ref,
                                 "dR_lo": round(float(np.percentile(d, 2.5)), 3),
                                 "dR_hi": round(float(np.percentile(d, 97.5)), 3)})
        ci = pd.DataFrame(rows)
        ci.to_csv(f"{args.out_prefix}_ci.csv", index=False)
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(curves_out).to_csv(f"{args.out_prefix}_curves.csv", index=False)
    res.to_csv(f"{args.out_prefix}_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
