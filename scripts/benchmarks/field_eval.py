#!/usr/bin/env python3
"""Score the Chabahar field test exactly as pre-registered in
``paper/a_zeroshot/revision_array_r1/FIELD_ANALYSIS_PLAN.md`` (commit feffa25). CPU only.

Inputs: detections of every source on the field inference frames (``--run-dir``, from
``run_field.sh`` / ``field_students.py``), the manifest ``data/field_chabahar/field_images.json``,
and the hand labels ``field_gt_coco.json`` (``cvat_field_to_coco.py``). Fused methods are built
here with the same functions and defaults as on the pool (``tmc.run_tmc``,
``fusion_baselines.build``), over all inference frames, so the temporal step sees the +-2
neighbours of every labeled frame; scoring uses the labeled frames only.

Operating thresholds come from the development core of the pool (protocol (a)): the lowest
score reaching precision 0.7 on the dev-core frames, class-agnostic, computed with the same
code as ``ops_metrics.evaluate(calib_ids=...)``. No field label touches a threshold.

Outputs (``--out-dir``, default results/revision_r1/field):
  field_ap.csv          AP / AP50 per method x matching x subset (all, per session) + block-bootstrap
                        paired intervals for the pre-declared comparisons
  field_ops.csv         operating point per method x subset (class-agnostic)
  field_size.csv        recall at the operating point by GT box size
  field_clean.csv       debris-free sessions (if any): false-alarm events per minute / hour
  field_thresholds.csv  the dev-core thresholds used
  field_eval.config.json

Usage:
    .venv/bin/python scripts/benchmarks/field_eval.py --run-dir results/zeroshot_ovod/field_v1
    .venv/bin/python scripts/benchmarks/field_eval.py --self-test   # synthetic GT, checks the plumbing
    # debris-free sessions only (item 6; needs no hand labels; students have no operating
    # threshold in the plan, so only zero-shot and fused methods are scored):
    .venv/bin/python scripts/benchmarks/field_eval.py --clean-only \
        --run-dir results/zeroshot_ovod/field_clean_v1 --out-dir results/revision_r1/field_clean
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fusion_baselines  # noqa: E402
import tmc  # noqa: E402
from bootstrap_ci import CachedEval, ci  # noqa: E402
from common import FIELD_GT, FIELD_MANIFEST  # noqa: E402
from ops_metrics import link_tracklets, match, nms_agnostic, pr_curve, threshold_for  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
POOL = REPO / "results/zeroshot_ovod/pool_v1"
TMCD = REPO / "results/tmc"
LABEL_EVERY, BLOCK_FRAMES, SEC_PER_LABELED = 12, 30, 2.0
TARGET_P, LINK_IOU, MAX_GAP, MIN_FRAMES = 0.7, 0.3, 2, 3

SRC_CANON = ["sam3-pcs", "owlv2", "grounding-dino", "yolo-world"]
SRC_TUNED = ["sam3-pcs-1008px-chunk7", "owlv2", "grounding-dino", "yolo-world"]
# method -> pool detections used for its dev-core threshold (None: no threshold, AP only)
POOL_DETS = {
    "sam3-pcs": POOL / "sam3-pcs_detections.json",
    "sam3-pcs-1008": POOL / "sam3-pcs-1008px-chunk7_detections.json",
    "owlv2": POOL / "owlv2_detections.json",
    "grounding-dino": POOL / "grounding-dino_detections.json",
    "yolo-world": POOL / "yolo-world_detections.json",
    "tmc": TMCD / "pool_canon4_baselines_tmc_detections.json",
    "tmc-tuned": TMCD / "pool_canon4r1008_vs_sam3_1008_tmc_detections.json",
    "consensus-tuned": TMCD / "pool_canon4r1008_vs_sam3_1008_consensus_detections.json",
    "wbf": TMCD / "pool_canon4_baselines_wbf_detections.json",
    "wbf-tuned": REPO / "results/revision_r1/r1_tuned_fusion_sens_wbf_detections.json",
}
REF = "sam3-pcs-1008"
COMPARISONS = [("tmc-tuned", "sam3-pcs-1008"), ("tmc", "sam3-pcs-1008"), ("wbf-tuned", "sam3-pcs-1008"),
               ("tmc-tuned", "consensus-tuned")]  # first = primary (plan)


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


# ---------------------------------------------------------------- methods
def build_methods(run_dir: Path, infer_images: list[dict]) -> dict[str, list[dict]]:
    frames = {im["id"]: (im["video"], im["frame_index"]) for im in infer_images}
    sizes = {im["id"]: (im["width"], im["height"]) for im in infer_images}
    load = lambda n: json.loads((run_dir / f"{n}_detections.json").read_text())  # noqa: E731
    m = {"sam3-pcs": load("sam3-pcs"), "sam3-pcs-1008": load("sam3-pcs-1008px-chunk7"),
         "owlv2": load("owlv2"), "grounding-dino": load("grounding-dino"), "yolo-world": load("yolo-world")}
    for tag, names in (("", SRC_CANON), ("-tuned", SRC_TUNED)):
        src = tmc.load_sources(run_dir, names)
        cl, sc = tmc.run_tmc(src, frames, "none")
        m["tmc" + tag] = tmc.to_detections(cl, sc)
        m["wbf" + tag] = fusion_baselines.build("wbf", src, frames, sizes)
        if tag:
            cl, sc = tmc.run_tmc(src, None, "none")
            m["consensus-tuned"] = tmc.to_detections(cl, sc)
    for p in sorted(run_dir.glob("student-f*_detections.json")):
        m[p.name.replace("_detections.json", "")] = json.loads(p.read_text())
    return m


# ---------------------------------------------------------------- thresholds (protocol (a))
def devcore_thresholds(methods: list[str]) -> dict[str, float]:
    gt = json.loads((POOL / "gt_coco.json").read_text())
    core = {Path(v).stem for v in json.load(open(REPO / "data/metadata/eval_core.json"))["videos"]}
    core = {c.replace(" (1)", "") for c in core}
    ids = {im["id"] for im in gt["images"] if im["video"] in core}
    gt_c = {"annotations": [a for a in gt["annotations"] if a["image_id"] in ids]}
    vo = {im["id"]: im["video"] for im in gt["images"]}
    n_gt = sum(1 for a in gt_c["annotations"] if not a.get("iscrowd", 0))
    out = {}
    for m in methods:
        p = POOL_DETS.get(m)
        if p is None or not p.exists():
            continue
        d = nms_agnostic([x for x in json.loads(p.read_text()) if x["image_id"] in ids])
        _, s, tp, *_r = match(gt_c, d, False, video_of=vo)
        prec, _, th = pr_curve(s, tp, n_gt)
        out[m] = float(threshold_for(prec, th, TARGET_P))
    return out


# ---------------------------------------------------------------- AP with block bootstrap
def blocks_of(images: list[dict]) -> dict[int, tuple]:
    return {im["id"]: (im["video"], im["frame_index"] // (LABEL_EVERY * BLOCK_FRAMES)) for im in images}


def _coco(d: dict) -> COCO:
    c = COCO()
    c.dataset = d
    quiet(c.createIndex)
    return c


def ap_table(gt_d: dict, methods: dict, subsets: dict) -> pd.DataFrame:
    """AP / AP50 per method x matching x subset (no intervals; comparisons_table has them)."""
    lab = {im["id"] for im in gt_d["images"]}
    agn_d = {**gt_d, "categories": [{"id": 1, "name": "debris"}],
             "annotations": [{**a, "category_id": 1} for a in gt_d["annotations"]]}
    rows = []
    for matching, G in (("class-agnostic", _coco(agn_d)), ("class-aware", _coco(gt_d))):
        for m, d in methods.items():
            d = [x for x in d if x["image_id"] in lab]
            if matching == "class-agnostic":
                d = [{**x, "category_id": 1} for x in nms_agnostic([dict(x) for x in d])]
            if not d:
                continue
            c = quiet(CachedEval, G, quiet(G.loadRes, d), sorted(lab))
            for sname, sub in subsets.items():
                r = c.accumulate(sub)
                rows.append({"matching": matching, "subset": sname, "method": m, "AP": round(r["AP"], 4),
                             "AP50": round(r["AP50"], 4), "n_frames": len(sub)})
    return pd.DataFrame(rows)


def comparisons_table(gt_d, methods, subsets, block, n_boot, seed) -> pd.DataFrame:
    """Every pre-declared comparison as its own row (a method can appear in several)."""
    lab = {im["id"] for im in gt_d["images"]}
    agn_d = {**gt_d, "categories": [{"id": 1, "name": "debris"}],
             "annotations": [{**a, "category_id": 1} for a in gt_d["annotations"]]}
    G = _coco(agn_d)
    rows = []
    for sname, sub in subsets.items():
        need = {x for c in COMPARISONS for x in c} | {m for m in methods if m.startswith("student-")}
        caches = {}
        for m in need:
            if m not in methods:
                continue
            d = [{**x, "category_id": 1} for x in nms_agnostic([dict(x) for x in methods[m] if x["image_id"] in lab])]
            if d:
                caches[m] = quiet(CachedEval, G, quiet(G.loadRes, d), sub)
        by_b = defaultdict(list)
        for i in sub:
            by_b[block[i]].append(i)
        keys = sorted(by_b)
        rng = np.random.default_rng(seed)
        boot = {m: np.empty(n_boot) for m in caches}
        for b in range(n_boot):
            ms = [i for g in rng.choice(len(keys), len(keys)) for i in by_b[keys[g]]]
            for m, c in caches.items():
                boot[m][b] = c.accumulate(ms)["AP"]
        pairs = list(COMPARISONS) + [(f"student-f{f}-sup_tmc", f"student-f{f}-sup") for f in range(5)]
        for a_, b_ in pairs:
            if a_ in caches and b_ in caches:
                lo, hi = ci(boot[a_] - boot[b_])
                rows.append({"subset": sname, "method": a_, "vs": b_,
                             "dAP": round(caches[a_].accumulate(sub)["AP"] - caches[b_].accumulate(sub)["AP"], 4),
                             "dCI_lo": round(lo, 4), "dCI_hi": round(hi, 4), "n_blocks": len(keys),
                             "primary": (a_, b_) == COMPARISONS[0]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- operating point
def ops_rows(gt_d: dict, methods: dict, thr: dict, subsets: dict, infer_images: list[dict]) -> tuple[list, list]:
    lab_imgs = {im["id"]: im for im in gt_d["images"]}
    video_of = {i: im["video"] for i, im in lab_imgs.items()}
    # consecutive labeled frames are adjacent for event linking (2 s apart)
    lab_frame = {i: (im["video"], im["frame_index"] // LABEL_EVERY) for i, im in lab_imgs.items()}
    inf_frame = {im["id"]: (im["video"], im["frame_index"]) for im in infer_images}
    boats = defaultdict(list)
    for b in gt_d.get("boats", []):
        boats[b["image_id"]].append(b["bbox"])
    trk_frames = defaultdict(set)
    for a in gt_d["annotations"]:
        trk_frames[a["track_id"]].add(a["image_id"])
    area_of = {}
    rows, size_rows = [], []
    for m, t in thr.items():
        if m not in methods:
            continue
        kept_all = [d for d in nms_agnostic([dict(x) for x in methods[m]]) if d["score"] >= t]
        # persistence inside each 5-frame burst, real 6-fps frame indices (bursts never touch)
        on_inf = [d for d in kept_all if d["image_id"] in inf_frame]
        img = np.array([d["image_id"] for d in on_inf]); box = np.array([d["bbox"] for d in on_inf], float).reshape(-1, 4)
        persistent = set()
        for tr in link_tracklets(np.arange(len(on_inf)), img, box, np.zeros(len(on_inf), int), inf_frame,
                                 LINK_IOU, MAX_GAP):
            if len(tr) >= MIN_FRAMES:
                persistent.update(int(r) for r in tr)
        for sname, sub in subsets.items():
            subs = set(sub)
            gt_sub = {"annotations": [a for a in gt_d["annotations"] if a["image_id"] in subs]}
            for variant in ("all", f"persist{MIN_FRAMES}"):
                dets = [d for k, d in enumerate(on_inf) if d["image_id"] in subs and
                        (variant == "all" or k in persistent)]
                im_, sc, tp, bx, ck, mtrk, n_gt_img, all_tr = match(gt_sub, dets, False, video_of=video_of)
                n_gt = len(gt_sub["annotations"])
                fp_rows = np.flatnonzero(~tp)
                ev = link_tracklets(fp_rows, im_, bx, ck, lab_frame, LINK_IOU, MAX_GAP)
                minutes = len(sub) * SEC_PER_LABELED / 60
                hit = {h for h, ok in zip(mtrk, tp) if ok}
                hit_tr = {h[1] for h in hit}
                # visible-time recall: per item, share of its labeled frames on which it is matched
                det_imgs = defaultdict(set)
                for r in np.flatnonzero(tp):
                    det_imgs[mtrk[r][1]].add(int(im_[r]))
                items = [tid for tid in trk_frames if trk_frames[tid] & subs]
                vt = [len(det_imgs[tid]) / len(trk_frames[tid] & subs) for tid in items]
                on_boat = sum(1 for r in fp_rows if any(
                    bb[0] <= bx[r][0] + bx[r][2] / 2 <= bb[0] + bb[2] and bb[1] <= bx[r][1] + bx[r][3] / 2 <= bb[1] + bb[3]
                    for bb in boats.get(int(im_[r]), [])))
                rows.append({"method": m, "subset": sname, "alarms": variant, "threshold": round(t, 4),
                             "precision": round(int(tp.sum()) / max(len(tp), 1), 4),
                             "recall": round(int(tp.sum()) / max(n_gt, 1), 4),
                             "FP_per_frame": round(len(fp_rows) / len(sub), 4),
                             "FA_events_per_min": round(len(ev) / minutes, 2),
                             "FA_events": len(ev), "FP_on_boats": on_boat,
                             "item_recall": round(len(hit_tr & set(items)) / max(len(items), 1), 4),
                             "visible_time_recall": round(float(np.mean(vt)) if vt else float("nan"), 4),
                             "n_items": len(items), "n_gt": n_gt, "n_frames": len(sub), "minutes": round(minutes, 2)})
                if sname == "all" and variant == "all":
                    if not area_of:
                        area_of = {a["id"]: a["bbox"][2] * a["bbox"][3] for a in gt_d["annotations"]}
                    hit_ids = _matched_gt_ids(gt_sub, dets)
                    for lo, hi, lab in ((0, 32 ** 2, "<32^2"), (32 ** 2, 96 ** 2, "32^2-96^2"), (96 ** 2, 1e12, ">96^2")):
                        g = [a["id"] for a in gt_sub["annotations"] if lo <= area_of[a["id"]] < hi]
                        size_rows.append({"method": m, "size": lab, "n_gt": len(g),
                                          "recall": round(sum(i in hit_ids for i in g) / max(len(g), 1), 4)})
    return rows, size_rows


def _matched_gt_ids(gt_sub: dict, dets: list[dict]) -> set:
    """GT annotation ids matched by ``match``'s greedy rule (track ids carry the annotation via id)."""
    tagged = {"annotations": [{**a, "track_id": a["id"]} for a in gt_sub["annotations"]]}
    _, _, tp, _, _, mtrk, _, _ = match(tagged, dets, False)
    return {h[1] for h, ok in zip(mtrk, tp) if ok}


# ---------------------------------------------------------------- debris-free sessions
def clean_rows(methods: dict, thr: dict, clean_images: list[dict], fps: float = 6.0) -> list[dict]:
    """Per session, plus "all": events are linked within a session and pooled over sessions."""
    frame = {im["id"]: (im["video"], im["frame_index"]) for im in clean_images}
    rows = []
    tot = defaultdict(lambda: {"n_frames": 0, "boxes": 0, "frames_fa": 0, "events": [], "per": 0})

    def row(v, m, t, n_frames, boxes, frames_fa, events, per):
        minutes = n_frames / fps / 60
        return {"session": v, "method": m, "threshold": round(t, 4), "minutes": round(minutes, 2),
                "n_frames": n_frames, "frames_with_FA_share": round(frames_fa / n_frames, 3),
                "FP_boxes_per_min": round(boxes / minutes, 2), "FA_events": len(events),
                "FA_events_per_min": round(len(events) / minutes, 2),
                "FA_events_per_hour": round(60 * len(events) / minutes, 1),
                f"persist{MIN_FRAMES}_events": per,
                f"persist{MIN_FRAMES}_events_per_min": round(per / minutes, 2),
                f"persist{MIN_FRAMES}_events_per_hour": round(60 * per / minutes, 1),
                "median_event_frames": float(np.median(events)) if events else 0.0}

    for v in sorted({im["video"] for im in clean_images}):
        ids = {im["id"] for im in clean_images if im["video"] == v}
        for m, t in thr.items():
            if m not in methods:
                continue
            d = [x for x in nms_agnostic([dict(x) for x in methods[m] if x["image_id"] in ids]) if x["score"] >= t]
            img = np.array([x["image_id"] for x in d]); box = np.array([x["bbox"] for x in d], float).reshape(-1, 4)
            tr = link_tracklets(np.arange(len(d)), img, box, np.zeros(len(d), int), frame, LINK_IOU, MAX_GAP)
            ev = [len(x) for x in tr]
            per = sum(n >= MIN_FRAMES for n in ev)
            nfa = len({x["image_id"] for x in d})
            rows.append(row(v, m, t, len(ids), len(d), nfa, ev, per))
            s = tot[m]
            s["n_frames"] += len(ids); s["boxes"] += len(d); s["frames_fa"] += nfa; s["events"] += ev; s["per"] += per
    for m, s in tot.items():
        rows.append(row("all", m, thr[m], s["n_frames"], s["boxes"], s["frames_fa"], s["events"], s["per"]))
    return rows


# ---------------------------------------------------------------- main
def run(gt_d: dict, methods: dict, infer_images: list[dict], clean_images: list[dict], out_dir: Path,
        n_boot: int, seed: int, thr: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [im["id"] for im in gt_d["images"]]
    subsets = {"all": ids}
    for v in sorted({im["video"] for im in gt_d["images"]}):
        subsets[v] = [im["id"] for im in gt_d["images"] if im["video"] == v]
    block = blocks_of(gt_d["images"])
    thr = thr if thr is not None else devcore_thresholds(list(methods))
    pd.DataFrame([{"method": k, "devcore_threshold_P0.7": round(v, 4)} for k, v in thr.items()]).to_csv(
        out_dir / "field_thresholds.csv", index=False)
    ap = ap_table(gt_d, methods, subsets)
    ap.to_csv(out_dir / "field_ap.csv", index=False)
    cmp_ = comparisons_table(gt_d, methods, {"all": ids}, block, n_boot, seed)
    cmp_.to_csv(out_dir / "field_comparisons.csv", index=False)
    ops, size = ops_rows(gt_d, methods, thr, subsets, infer_images)
    pd.DataFrame(ops).to_csv(out_dir / "field_ops.csv", index=False)
    pd.DataFrame(size).to_csv(out_dir / "field_size.csv", index=False)
    if clean_images:
        pd.DataFrame(clean_rows(methods, thr, clean_images)).to_csv(out_dir / "field_clean.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 400):
        print(ap[(ap.matching == "class-agnostic") & (ap.subset == "all")].to_string(index=False))
        print(cmp_.to_string(index=False))
        o = pd.DataFrame(ops)
        print(o[o.subset == "all"].to_string(index=False))


def self_test(out_dir: Path) -> None:
    """Synthetic check: 2 sessions, 60 labeled frames each, one static item per session. Method
    'good' hits every item on every frame and its burst neighbours; 'bad' adds a static false box;
    expected AP 1 vs lower, recall 1, FA events 0 vs 1 per session."""
    imgs, infer, ann, iid = [], [], [], 0
    for v in ("s1", "s2"):
        for k in range(60 * LABEL_EVERY):
            near = min(k % LABEL_EVERY, LABEL_EVERY - k % LABEL_EVERY) <= 2
            if not near:
                continue
            iid += 1
            im = {"id": iid, "video": v, "frame_index": k, "width": 1920, "height": 1080, "file_name": f"{v}/{k}.jpg"}
            infer.append(im)
            if k % LABEL_EVERY == 0:
                imgs.append(im)
                ann.append({"id": len(ann) + 1, "image_id": iid, "category_id": 1, "bbox": [100, 100, 40, 40],
                            "area": 1600, "iscrowd": 0, "track_id": f"{v}:t0"})
    gt_d = {"images": imgs, "annotations": ann, "boats": [], "categories": [{"id": 1, "name": "plastic_bottle"}]}
    good = [{"image_id": im["id"], "category_id": 1, "bbox": [101, 101, 40, 40], "score": 0.9} for im in infer]
    bad = good + [{"image_id": im["id"], "category_id": 1, "bbox": [900, 500, 50, 50], "score": 0.95} for im in infer]
    lab_ids = {im["id"] for im in imgs}  # 'flicker': a false box on labeled frames only -> no persistence
    flicker = good + [{"image_id": i, "category_id": 1, "bbox": [900, 500, 50, 50], "score": 0.95} for i in lab_ids]
    methods = {"sam3-pcs-1008": bad, "tmc-tuned": good, "tmc": good, "wbf-tuned": bad, "consensus-tuned": good,
               "owlv2": flicker}
    run(gt_d, methods, infer, [], out_dir, n_boot=50, seed=0, thr={m: 0.5 for m in methods})
    ops = pd.read_csv(out_dir / "field_ops.csv")
    a = ops[(ops.subset == "all") & (ops.alarms == "all")].set_index("method")
    assert a.loc["tmc-tuned", "recall"] == 1 and a.loc["tmc-tuned", "FA_events"] == 0, a
    assert a.loc["sam3-pcs-1008", "FA_events"] == 2 and a.loc["sam3-pcs-1008", "item_recall"] == 1, a
    p3 = ops[(ops.subset == "all") & (ops.alarms == "persist3")].set_index("method")
    assert a.loc["owlv2", "FA_events"] == 2 and p3.loc["owlv2", "FA_events"] == 0, (a, p3)
    assert p3.loc["sam3-pcs-1008", "FA_events"] == 2, p3
    apd = pd.read_csv(out_dir / "field_ap.csv")
    g = apd[(apd.matching == "class-agnostic") & (apd.subset == "all")].set_index("method")["AP50"]
    assert g["tmc-tuned"] == 1 and g["sam3-pcs-1008"] < 1, g
    # debris-free item 6: a static false box on every frame of a 60-s clean session at 6 fps is
    # one event; one on every 3rd frame only (gaps of 2) is still one event; isolated single-frame
    # boxes 10 frames apart are separate events and fail the persistence rule.
    cimgs = [{"id": 10_000 + k, "video": "c1", "frame_index": k} for k in range(360)]
    static = [{"image_id": im["id"], "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9} for im in cimgs]
    sparse = [dict(x) for x in static if (x["image_id"] - 10_000) % 3 == 0]
    single = [dict(x) for x in static if (x["image_id"] - 10_000) % 10 == 0]
    cr = pd.DataFrame(clean_rows({"a": static, "b": sparse, "c": single}, {"a": 0.5, "b": 0.5, "c": 0.5}, cimgs))
    cr = cr[cr.session != "all"].set_index("method")
    assert cr.loc["a", "minutes"] == 1 and cr.loc["a", "FA_events_per_min"] == 1, cr
    assert cr.loc["b", "FA_events_per_min"] == 1 and cr.loc["b", f"persist{MIN_FRAMES}_events_per_min"] == 1, cr
    assert cr.loc["c", "FA_events_per_min"] == 36 and cr.loc["c", f"persist{MIN_FRAMES}_events_per_min"] == 0, cr
    print("SELF-TEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=REPO / "results/zeroshot_ovod/field_v1")
    ap.add_argument("--gt", type=Path, default=FIELD_GT)
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/revision_r1/field")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--clean-only", action="store_true",
                    help="score only the debris-free sessions (item 6); --run-dir may hold only their frames")
    a = ap.parse_args()
    if a.self_test:
        self_test(a.out_dir / "selftest")
        return
    meta = json.loads(FIELD_MANIFEST.read_text())
    if a.clean_only:
        clean = [im for im in meta["images"] if im["infer"] and im.get("debris_free")]
        methods = build_methods(a.run_dir, clean)
        thr = devcore_thresholds(list(methods))
        a.out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"method": k, "devcore_threshold_P0.7": round(v, 4)} for k, v in thr.items()]).to_csv(
            a.out_dir / "field_thresholds.csv", index=False)
        rows = pd.DataFrame(clean_rows(methods, thr, clean))
        rows.to_csv(a.out_dir / "field_clean.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 400):
            print(rows.to_string(index=False))
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                             text=True).stdout.strip()
        (a.out_dir / "field_eval.config.json").write_text(json.dumps(
            {**{k: str(v) for k, v in vars(a).items()}, "git_hash": git, "plan": "FIELD_ANALYSIS_PLAN.md item 6 "
             "(feffa25, amendment 2026-11-07)", "target_precision": TARGET_P, "link_iou": LINK_IOU,
             "max_gap": MAX_GAP, "min_frames": MIN_FRAMES, "n_frames": len(clean)}, indent=1))
        return
    gt_d = json.loads(a.gt.read_text())
    infer = [im for im in meta["images"] if im["infer"]]
    clean = [im for im in infer if im.get("debris_free")]
    methods = build_methods(a.run_dir, infer)
    clean_ids = {im["id"] for im in clean}
    if clean and not any(d["image_id"] in clean_ids for k in ("sam3-pcs", "sam3-pcs-1008", "owlv2", "grounding-dino") for d in methods[k]):
        # run dir predates the debris-free sessions (e.g. field_v1): scoring them would report 0 FAs
        print(f"NOTE: {a.run_dir.name} has no detections on the {len(clean)} debris-free frames; "
              "field_clean.csv skipped (use the merged run, or --clean-only on field_clean_v1)")
        infer = [im for im in infer if im["id"] not in clean_ids]
        clean = []
    run(gt_d, methods, infer, clean, a.out_dir, a.n_boot, a.seed)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    (a.out_dir / "field_eval.config.json").write_text(json.dumps(
        {**{k: str(v) for k, v in vars(a).items()}, "git_hash": git, "plan": "FIELD_ANALYSIS_PLAN.md (feffa25)",
         "target_precision": TARGET_P, "link_iou": LINK_IOU, "max_gap": MAX_GAP, "min_frames": MIN_FRAMES,
         "block_frames": BLOCK_FRAMES}, indent=1))


if __name__ == "__main__":
    main()
