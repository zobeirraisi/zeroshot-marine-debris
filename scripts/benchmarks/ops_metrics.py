"""Operational metrics for zero-shot / fused detectors (paper-A resubmission, R4).

AP averages over all thresholds and classes; a monitoring deployment runs at *one*
threshold and mostly asks "is there debris, and how many false alarms will an operator
see?". This script reports, per detection file and per subset (full / surface /
underwater), at IoU 0.5:

* **Recall at fixed precision** (R@P 0.5 / 0.7 / 0.9) from the pooled (micro) PR curve
  over all images -- read off the curve, so the threshold is implicitly test-selected;
  this is the standard curve summary, reported as such.
* **A deployable operating point**: for each grouped fold (GroupKFold by catalog
  `source_group`), the lowest score threshold reaching precision >= --target-precision on
  the *other* folds is applied to the held-out fold. Pooled over folds -> precision,
  recall, false positives per image (FPPI), and two per-minute rates of video at the clip's
  annotated frame rate (annotated frames are consecutive at ~6 fps, so a video contributes
  n_frames / annotated_fps seconds): ``op_FP_dets_per_min`` counts every false-positive box in every frame, and
  ``op_FA_events_per_min`` counts **false-alarm events** -- false positives linked across
  frames of one video (same class in class-aware mode) at IoU >= 0.3, tolerating up to 2
  missed frames, so one persistent false box is one alarm, not 30 per second.
  ``op_track_recall`` is the event-level counterpart on the true side: the fraction of
  annotated object tracks (video, track_id) detected in at least one frame.
* A **persistence filter** (``--min-event-frames``, default 3, fixed before looking at
  results): at the same thresholds, a detection raises an alarm only when it links into a
  tracklet of >= N frames (TPs and FPs linked alike) -> ``persistN_*`` columns.
* A source-group bootstrap 95% interval on the class-agnostic R@P0.7.

Two matching modes: **class-aware** (a detection is a TP only for a same-class GT) and
**class-agnostic** ("debris present": category ignored after class-agnostic NMS at IoU
0.5, keeping the highest score -- otherwise one object proposed under three class names
would count as two false alarms).

Detections are stored at conf >= 0.1 for most runs, so recall levels needing a lower
threshold are unreachable and read as the curve's maximum recall.

Usage:
    .venv/bin/python scripts/benchmarks/ops_metrics.py --run-dir results/zeroshot_ovod/20260718 \
        --dets sam3-pcs owlv2 results/tmc/eval_all16_tmc_detections.json \
        --out results/ops_metrics/eval_core.csv
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import annotated_fps
from tmc import iou_matrix

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG = REPO_ROOT / "data" / "metadata" / "video_catalog.csv"
PRECISIONS = (0.5, 0.7, 0.9)


def nms_agnostic(dets: list[dict], iou: float = 0.5) -> list[dict]:
    by_img = defaultdict(list)
    for d in dets:
        by_img[d["image_id"]].append(d)
    out = []
    for ds in by_img.values():
        ds.sort(key=lambda d: -d["score"])
        B = np.array([d["bbox"] for d in ds], float)
        M = iou_matrix(B, B)
        keep = np.ones(len(ds), bool)
        for i in range(len(ds)):
            if keep[i]:
                keep[i + 1:] &= M[i, i + 1:] < iou
        out.extend(d for d, k in zip(ds, keep) if k)
    return out


def match(gt: dict, dets: list[dict], class_aware: bool, iou_thr: float = 0.5, video_of: dict | None = None):
    """Greedy score-ordered matching per image (and class). Returns per-detection arrays
    (image_id, score, is_tp, box, class key, matched GT track or None) and per-image GT counts."""
    gts, trk = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if not a.get("iscrowd", 0):
            key = (a["image_id"], a["category_id"] if class_aware else 0)
            gts[key].append(a["bbox"])
            trk[key].append(((video_of or {}).get(a["image_id"]), a.get("track_id", a["id"])))
    dd = defaultdict(list)
    for d in dets:
        dd[(d["image_id"], d["category_id"] if class_aware else 0)].append(d)
    img, score, tp, box, ckey, mtrk = [], [], [], [], [], []
    for key, ds in dd.items():
        ds.sort(key=lambda d: -d["score"])
        g = np.array(gts.get(key, []), float).reshape(-1, 4)
        M = iou_matrix(np.array([d["bbox"] for d in ds], float), g)
        used = np.zeros(len(g), bool)
        for i, d in enumerate(ds):
            hit = None
            if len(g):
                cand = np.where(~used & (M[i] >= iou_thr))[0]
                if len(cand):
                    j = cand[M[i, cand].argmax()]
                    used[j] = True
                    hit = trk[key][j]
            img.append(key[0]); score.append(d["score"]); tp.append(hit is not None)
            box.append(d["bbox"]); ckey.append(key[1]); mtrk.append(hit)
    n_gt = defaultdict(int)
    for (im, _), g in gts.items():
        n_gt[im] += len(g)
    all_tracks = {t for ts in trk.values() for t in ts}
    return (np.array(img), np.array(score), np.array(tp, bool), np.array(box, float).reshape(-1, 4),
            np.array(ckey), mtrk, n_gt, all_tracks)


def count_events(rows: np.ndarray, img: np.ndarray, box: np.ndarray, ckey: np.ndarray,
                 frame_of_img: dict, link_iou: float = 0.3, max_gap: int = 2) -> list[int]:
    """Each tracklet's length in frames (see ``link_tracklets``)."""
    return [len(m) for m in link_tracklets(rows, img, box, ckey, frame_of_img, link_iou, max_gap)]


def link_tracklets(rows: np.ndarray, img: np.ndarray, box: np.ndarray, ckey: np.ndarray,
                   frame_of_img: dict, link_iou: float = 0.3, max_gap: int = 2) -> list[list[int]]:
    """Link the detections ``rows`` into tracklets per video (same class key, IoU >=
    link_iou to the track's last box, at most ``max_gap`` missed frames in between);
    returns each tracklet's member rows (one detection per frame)."""
    by_vid = defaultdict(list)
    for r in rows:
        v, f = frame_of_img[img[r]]
        by_vid[v].append((f, r))
    lengths = []
    for dets in by_vid.values():
        dets.sort()
        tracks: list[list] = []  # [last_frame, last_box, class_key, member rows]
        active: list[list] = []  # tracks that can still be extended, in creation order
        f_idx = 0
        while f_idx < len(dets):
            f = dets[f_idx][0]
            frame_rows = []
            while f_idx < len(dets) and dets[f_idx][0] == f:
                frame_rows.append(dets[f_idx][1]); f_idx += 1
            # frames arrive in increasing order, so a track that is too old now stays too
            # old: pruning it is exact and keeps the per-frame work bounded (Array R1 speed-up;
            # same output as the original all-tracks scan, checked in recall_vs_fa.py's test)
            active = [t for t in active if f - t[0] <= max_gap + 1]
            live = list(active)
            n0 = len(live)
            taken = np.zeros(n0, dtype=bool)
            live_box = np.array([t[1] for t in live], dtype=float).reshape(-1, 4)
            live_key = [t[2] for t in live]
            for r in frame_rows:
                bi = None
                if n0:
                    ious = iou_matrix(box[r][None], live_box)[0]
                    ok = ~taken & np.array([k == ckey[r] for k in live_key]) & (ious >= link_iou)
                    if ok.any():
                        m = ious[ok].max()
                        bi = int(np.flatnonzero(ok & (ious == m))[-1])  # ties: last, as before
                if bi is None:
                    t = [f, box[r], ckey[r], [r]]
                    tracks.append(t); active.append(t)
                else:
                    live[bi][0], live[bi][1] = f, box[r]
                    live[bi][3].append(r); taken[bi] = True
        lengths.extend(t[3] for t in tracks)
    return lengths


def _link_tracklets_reference(rows, img, box, ckey, frame_of_img, link_iou=0.3, max_gap=2):
    """The original O(tracks^2) implementation, kept to test link_tracklets against."""
    by_vid = defaultdict(list)
    for r in rows:
        v, f = frame_of_img[img[r]]
        by_vid[v].append((f, r))
    lengths = []
    for dets in by_vid.values():
        dets.sort()
        tracks: list[list] = []
        f_idx = 0
        while f_idx < len(dets):
            f = dets[f_idx][0]
            frame_rows = []
            while f_idx < len(dets) and dets[f_idx][0] == f:
                frame_rows.append(dets[f_idx][1]); f_idx += 1
            live = [t for t in tracks if f - t[0] <= max_gap + 1]
            taken = set()
            for r in frame_rows:
                best, bi = link_iou, None
                for ti, t in enumerate(live):
                    if ti in taken or t[2] != ckey[r]:
                        continue
                    iou = iou_matrix(box[r][None], np.asarray(t[1])[None])[0, 0]
                    if iou >= best:
                        best, bi = iou, ti
                if bi is None:
                    t = [f, box[r], ckey[r], [r]]
                    tracks.append(t); live.append(t); taken.add(len(live) - 1)
                else:
                    live[bi][0], live[bi][1] = f, box[r]
                    live[bi][3].append(r); taken.add(bi)
        lengths.extend(t[3] for t in tracks)
    return lengths


def pr_curve(score: np.ndarray, tp: np.ndarray, n_gt: int):
    o = np.argsort(-score, kind="stable")
    ctp, cfp = np.cumsum(tp[o]), np.cumsum(~tp[o])
    return ctp / np.maximum(ctp + cfp, 1), ctp / max(n_gt, 1), score[o]


def recall_at(prec: np.ndarray, rec: np.ndarray, p: float) -> float:
    ok = prec >= p
    return float(rec[ok].max()) if ok.any() else 0.0


def threshold_for(prec: np.ndarray, thr: np.ndarray, p: float) -> float:
    """Lowest score threshold whose cumulative precision is still >= p (inf if never)."""
    ok = np.where(prec >= p)[0]
    return float(thr[ok.max()]) if len(ok) else np.inf


def evaluate(gt: dict, dets: list[dict], img_ids: list[int], group_of_img: dict, seconds_of_img: dict,
             frame_of_img: dict, class_aware: bool, target_p: float, folds: int, n_boot: int, seed: int,
             min_frames: int = 0, calib_ids: list[int] | None = None) -> dict:
    """``calib_ids`` (Array R1.5): take ONE threshold from these images (e.g. the development
    core) and apply it to every evaluated image, so no label of the evaluated set touches the
    threshold. Default: the grouped cross-fitting described in the module docstring."""
    t_cal = None
    if calib_ids:
        cal = set(calib_ids)
        dc = [d for d in dets if d["image_id"] in cal]
        if not class_aware:
            dc = nms_agnostic(dc)
        gt_c = {"annotations": [a for a in gt["annotations"] if a["image_id"] in cal]}
        vo = {i: v for i, (v, _) in frame_of_img.items()}
        _, s_c, tp_c, *_r, n_gt_c, _ = match(gt_c, dc, class_aware, video_of=vo)
        p_c, _, th_c = pr_curve(s_c, tp_c, sum(n_gt_c[i] for i in calib_ids))
        t_cal = threshold_for(p_c, th_c, target_p)
    sel = set(img_ids)
    dets = [d for d in dets if d["image_id"] in sel]
    if not class_aware:
        dets = nms_agnostic(dets)
    gt_sub = {"annotations": [a for a in gt["annotations"] if a["image_id"] in sel]}
    video_of = {i: v for i, (v, _) in frame_of_img.items()}
    img, score, tp, box, ckey, mtrk, n_gt_img, all_tracks = match(gt_sub, dets, class_aware, video_of=video_of)
    n_gt = sum(n_gt_img[i] for i in img_ids)
    prec, rec, _ = pr_curve(score, tp, n_gt)
    row = {f"R@P{p}": round(recall_at(prec, rec, p), 4) for p in PRECISIONS}
    row["max_recall"] = round(float(rec[-1]) if len(rec) else 0.0, 4)

    # grouped-CV operating point
    ids = np.array(img_ids)
    groups = np.array([group_of_img[i] for i in ids])
    k = min(folds, len(set(groups)))
    TP = FP = 0
    thresholds, fp_rows, hit_tracks = [], [], set()
    pTP = pFP = 0; p_fp_rows, p_hit_tracks = [], set()  # after the persistence filter
    splits = ([(None, np.arange(len(ids)))] if t_cal is not None
              else GroupKFold(n_splits=k).split(ids, groups=groups))
    for tr, te in splits:
        te_set = set(ids[te])
        if t_cal is not None:
            t = t_cal
        else:
            tr_set = set(ids[tr])
            m_tr = np.isin(img, list(tr_set))
            p_tr, _, t_tr = pr_curve(score[m_tr], tp[m_tr], sum(n_gt_img[i] for i in tr_set))
            t = threshold_for(p_tr, t_tr, target_p)
        thresholds.append(t)
        m_te = np.isin(img, list(te_set)) & (score >= t)
        TP += int(tp[m_te].sum()); FP += int((~tp[m_te]).sum())
        fp_rows.extend(np.flatnonzero(m_te & ~tp))
        hit_tracks.update(mtrk[r] for r in np.flatnonzero(m_te & tp))
        if min_frames:
            # alarm only when a thresholded detection persists: link all kept detections (TP
            # and FP alike, as a deployed system cannot tell them apart) and drop tracklets
            # shorter than min_frames frames
            kept = [r for m in link_tracklets(np.flatnonzero(m_te), img, box, ckey, frame_of_img)
                    if len(m) >= min_frames for r in m]
            kept = np.array(kept, int)
            pTP += int(tp[kept].sum()); pFP += int((~tp[kept]).sum())
            p_fp_rows.extend(kept[~tp[kept]])
            p_hit_tracks.update(mtrk[r] for r in kept[tp[kept]])
    minutes = sum(seconds_of_img[i] for i in img_ids) / 60
    events = count_events(np.array(fp_rows, int), img, box, ckey, frame_of_img)
    row.update({f"op_P(target{target_p})": round(TP / max(TP + FP, 1), 4), "op_recall": round(TP / max(n_gt, 1), 4),
                "op_track_recall": round(len(hit_tracks) / max(len(all_tracks), 1), 4),
                "op_FPPI": round(FP / len(img_ids), 4),
                "op_FA_events_per_100_frames": round(100 * len(events) / len(img_ids), 2), "op_FP_dets_per_min": round(FP / minutes, 1),
                "op_FA_events_per_min": round(len(events) / minutes, 1),
                "op_FA_event_median_frames": float(np.median(events)) if events else 0.0,
                "op_thr_median": round(float(np.median(thresholds)), 3)})
    if min_frames:
        pev = count_events(np.array(p_fp_rows, int), img, box, ckey, frame_of_img)
        pre = f"persist{min_frames}_"
        row.update({pre + "P": round(pTP / max(pTP + pFP, 1), 4), pre + "recall": round(pTP / max(n_gt, 1), 4),
                    pre + "track_recall": round(len(p_hit_tracks) / max(len(all_tracks), 1), 4),
                    pre + "FA_events_per_min": round(len(pev) / minutes, 1),
                    pre + "FA_events_per_100_frames": round(100 * len(pev) / len(img_ids), 2)})

    # source-group bootstrap of R@P0.7
    if n_boot:
        rng = np.random.default_rng(seed)
        keys = sorted(set(groups))
        rows_of = {g: np.where(np.isin(img, ids[groups == g]))[0] for g in keys}
        ngt_of = {g: sum(n_gt_img[i] for i in ids[groups == g]) for g in keys}
        vals = []
        for _ in range(n_boot):
            gs = [keys[j] for j in rng.choice(len(keys), len(keys))]
            r = np.concatenate([rows_of[g] for g in gs])
            p_b, r_b, _ = pr_curve(score[r], tp[r], sum(ngt_of[g] for g in gs))
            vals.append(recall_at(p_b, r_b, 0.7))
        row["R@P0.7_lo"], row["R@P0.7_hi"] = (round(float(x), 4) for x in np.percentile(vals, [2.5, 97.5]))
    row["n_images"], row["n_gt"], row["n_gt_tracks"], row["minutes"] = len(img_ids), n_gt, len(all_tracks), round(minutes, 2)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="dir with gt_coco.json + image_conditions.json")
    ap.add_argument("--dets", nargs="+", required=True,
                    help="detection files: a source name in --run-dir (e.g. sam3-pcs) or a path to a *_detections.json")
    ap.add_argument("--target-precision", type=float, default=0.7)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-event-frames", type=int, default=3,
                    help="persistence filter (pre-declared): an alarm needs >= N linked frames; 0 = off")
    ap.add_argument("--calib", default="",
                    help="Array R1.5: subset whose labels fix ONE threshold for every other subset (e.g. devcore); "
                         "default: grouped cross-fitting within each subset")
    ap.add_argument("--subsets", default="", help="comma-separated subsets to report (default: all)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gt = json.loads((args.run_dir / "gt_coco.json").read_text())
    cond = json.loads((args.run_dir / "image_conditions.json").read_text())
    cat = pd.read_csv(CATALOG)
    # catalog filenames may carry a download suffix like " (1)"; frame folders use the bare stem
    stem = lambda f: re.sub(r" \(\d+\)$", "", Path(f).stem)  # noqa: E731
    group_of_video = {stem(f): str(g) for f, g in zip(cat["filename"], cat["source_group"])}
    fps_of_video = {stem(f): float(x) for f, x in zip(cat["filename"], cat["fps"])}
    vid = {im["id"]: im["video"] for im in gt["images"]}
    group_of_img = {i: group_of_video.get(v, v) for i, v in vid.items()}
    # annotated frames are sampled at ~6 fps (extract_frames.py), not at the native rate
    seconds_of_img = {i: 1.0 / annotated_fps(fps_of_video.get(v, 30.0)) for i, v in vid.items()}
    frame_of_img = {im["id"]: (im["video"], im["frame_index"]) for im in gt["images"]}
    ids = sorted(vid)
    subsets = {"full": ids, "surface": [i for i in ids if not cond[str(i)]["underwater"]],
               "underwater": [i for i in ids if cond[str(i)]["underwater"]]}
    # 109-video pool: held-out = videos whose source group is not in the development core
    # (same definition as tmc_eval.py)
    core_stems = {stem(v) for v in json.load(open(REPO_ROOT / "data/metadata/eval_core.json"))["videos"]}
    core_groups = {group_of_video.get(v, v) for v in core_stems}
    if set(vid.values()) & core_stems and set(vid.values()) - core_stems:
        held = [i for i in ids if group_of_img[i] not in core_groups]
        subsets.update({"devcore": [i for i in ids if vid[i] in core_stems], "heldout": held,
                        "heldout-surface": [i for i in held if not cond[str(i)]["underwater"]],
                        "heldout-underwater": [i for i in held if cond[str(i)]["underwater"]]})

    calib_ids = subsets[args.calib] if args.calib else None
    if args.subsets:
        subsets = {k: v for k, v in subsets.items() if k in args.subsets.split(",")}
    rows = []
    for spec in args.dets:
        p = Path(spec)
        path = p if p.suffix == ".json" else args.run_dir / f"{spec}_detections.json"
        name = path.name.replace("_detections.json", "")
        dets = json.loads(path.read_text())
        for mode in ("class-aware", "class-agnostic"):
            for s, sub in subsets.items():
                r = evaluate(gt, dets, sub, group_of_img, seconds_of_img, frame_of_img, mode == "class-aware",
                             args.target_precision, args.folds, args.n_boot, args.seed, args.min_event_frames,
                             calib_ids if s != args.calib else None)
                rows.append({"method": name, "matching": mode, "subset": s,
                             "threshold_from": (args.calib if calib_ids and s != args.calib else "grouped-CV"), **r})
        print("done", name, flush=True)
    res = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    args.out.with_suffix(".config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()},
                                                                "git_hash": git}, indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
