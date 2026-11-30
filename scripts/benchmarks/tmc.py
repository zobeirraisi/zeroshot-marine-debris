"""Temporal multi-model consensus (TMC): training-free fusion of frozen OV detectors.

Contribution C1 of the paper-A resubmission (RESUBMISSION_PLAN.md, "Method direction v3").
The pilot code (`verifier_pilot.py` + `fusion_variants.py`) computes the same score as a
by-product of a 60-column verifier feature table; this module is the method alone, with no
learned component and no ground truth, so it can also label unannotated video (C2's
teacher).

Given detections from several *sources* (one detector checkpoint x one prompt set each):

1. **Cluster.** Per (frame, class), pool all sources' boxes, sort by score, and greedily
   group boxes with IoU >= ``cluster_iou`` to the highest-scoring unassigned box. The
   cluster box is the score-weighted mean of its members.
2. **Consensus score.** ``c = mean_src_score * n_models``, where ``mean_src_score`` is the
   mean over sources that fired of each source's best score in the cluster, and
   ``n_models`` counts distinct detector checkpoints among those sources (prompt variants
   of one model count once -- the pilot showed model diversity, not prompt diversity,
   carries the gain).
3. **Temporal averaging.** For each offset ``o`` in ``offsets``, link the cluster to the
   same-class cluster of maximum IoU in frame ``t+o`` of the same video, if that IoU is
   >= ``link_iou``; take the linked cluster's best single-source score (0 when unlinked or
   when the frame does not exist). The final score is
   ``n_models * (mean_src_score + sum_o linked_score_o) / (1 + len(offsets))``: a fixed-
   window average with zero padding, so isolated one-frame clusters are down-weighted.

This is exactly the "fusion, temporally averaged score" variant reported in pilot v2
(surface AP 0.290 on the 30-video eval core, all 16 sources); `--check-parity` reproduces
it from the stored detections.

**Class assignment.** Steps 1-3 are class-aware: one object proposed as "plastic bag" by
one model and "plastic bottle" by another becomes two clusters, both kept. COCO AP rewards
that hedging, but a deployed detector must report one class per object, and the hedged
scores are not comparable across classes (`ops_metrics.py`: class-aware micro R@P0.7 ~0).
Two pre-declared ways to resolve it (`--class-assign`):

* ``nms``  -- run steps 1-3, then class-agnostic NMS at IoU ``assign_iou`` keeping the
  highest-scoring class hypothesis of each object.
* ``vote`` -- cluster across classes (step 1 with the class ignored), score agreement
  and temporal links class-agnostically, and give each cluster the class with the largest
  summed member score.

Usage:
    # fuse every *_detections.json source in a run dir (4 models x 4 prompt sets)
    .venv/bin/python scripts/benchmarks/tmc.py --run-dir results/zeroshot_ovod/20260718 \
        --sources all16 --out results/tmc/eval_all16_tmc_detections.json
    # parity check against the pilot's number
    .venv/bin/python scripts/benchmarks/tmc.py --check-parity
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ORIG_MODELS = ["sam3-pcs", "owlv2", "grounding-dino", "yolo-world"]
PROMPT_SUFFIXES = ["", "+p-marine", "+p-ensemble", "+p-negative"]
SOURCE_SETS = {
    "all16": [f"{m}{p}" for m in ORIG_MODELS for p in PROMPT_SUFFIXES],
    "sam3_owl_x1": ["sam3-pcs", "owlv2"],
    "sam3_owl_x4": [f"{m}{p}" for m in ("sam3-pcs", "owlv2") for p in PROMPT_SUFFIXES],
    # one pass per detector (canonical prompts): ~the all16 committee at 1/4 of the cost
    "canon4": list(ORIG_MODELS),
    # label-independence check: committee without SAM3 (the pre-annotation model)
    "nosam3_x4": [f"{m}{p}" for m in ORIG_MODELS if m != "sam3-pcs" for p in PROMPT_SUFFIXES],
    "nosam3_x1": [m for m in ORIG_MODELS if m != "sam3-pcs"],
}


def git_hash() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                          text=True).stdout.strip()


def model_of(source: str) -> str:
    """Detector checkpoint a source belongs to: the run name minus its prompt-set /
    conf suffix (``owlv2-large+p-marine`` -> ``owlv2-large``)."""
    return source.split("+")[0]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xywh boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0, None], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1, None], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


@dataclass
class Clusters:
    """One row per cluster. ``per_src[k, s]`` = best score of source s in cluster k (0 if
    s did not fire there)."""
    image_id: np.ndarray
    category_id: np.ndarray
    box: np.ndarray  # (N, 4) xywh
    per_src: np.ndarray  # (N, S)
    sources: list[str]
    agnostic: bool = False  # clustered across classes (category_id = voted class)

    def __len__(self) -> int:
        return len(self.image_id)

    @property
    def max_score(self) -> np.ndarray:
        return self.per_src.max(1)

    @property
    def mean_src_score(self) -> np.ndarray:
        fired = self.per_src > 0
        return self.per_src.sum(1) / np.maximum(fired.sum(1), 1)

    @property
    def n_models(self) -> np.ndarray:
        models = sorted({model_of(s) for s in self.sources})
        cols = {m: [i for i, s in enumerate(self.sources) if model_of(s) == m] for m in models}
        return sum((self.per_src[:, c] > 0).any(1).astype(int) for c in cols.values())


def cluster(sources: dict[str, list[dict]], cluster_iou: float = 0.55, agnostic: bool = False) -> Clusters:
    """Greedy per-(image, class) clustering of all sources' detections (step 1). With
    ``agnostic`` the class is ignored when grouping, and each cluster takes the class with
    the largest summed member score (the ``vote`` class assignment)."""
    names = list(sources)
    pooled: dict[tuple[int, int], list[tuple[float, int, list[float], int]]] = defaultdict(list)
    for si, name in enumerate(names):
        for d in sources[name]:
            key = (d["image_id"], 0 if agnostic else d["category_id"])
            pooled[key].append((d["score"], si, d["bbox"], d["category_id"]))
    img, cat, boxes_out, per_src_out = [], [], [], []
    for (im, c), dets in pooled.items():
        dets.sort(key=lambda t: -t[0])
        scores = np.array([d[0] for d in dets])
        src = np.array([d[1] for d in dets])
        boxes = np.array([d[2] for d in dets], dtype=float)
        cats = np.array([d[3] for d in dets])
        assigned = np.zeros(len(dets), dtype=bool)
        for i in range(len(dets)):
            if assigned[i]:
                continue
            ious = iou_matrix(boxes[i:i + 1], boxes)[0]
            # a box always joins its own cluster (a zero-area box has self-IoU 0)
            members = np.union1d(np.where((ious >= cluster_iou) & ~assigned)[0], [i])
            assigned[members] = True
            ps = np.zeros(len(names))
            np.maximum.at(ps, src[members], scores[members])
            w = scores[members]
            if agnostic:
                u, inv = np.unique(cats[members], return_inverse=True)
                c = int(u[np.bincount(inv, weights=w).argmax()])
            img.append(im); cat.append(c)
            boxes_out.append((boxes[members] * w[:, None]).sum(0) / w.sum())
            per_src_out.append(ps)
    return Clusters(np.array(img), np.array(cat), np.array(boxes_out).reshape(-1, 4),
                    np.array(per_src_out).reshape(-1, len(names)), names, agnostic)


def linked_scores(cl: Clusters, frames: dict[int, tuple[str, int]], offsets: tuple[int, ...],
                  link_iou: float = 0.3) -> np.ndarray:
    """(N, len(offsets)) best single-source score of the max-IoU same-class cluster in
    frame t+o of the same video (0 if none reaches ``link_iou``) -- step 3's links."""
    key_to_img = {v: k for k, v in frames.items()}
    by_img_cls: dict[tuple[int, int], list[int]] = defaultdict(list)
    for k, (im, c) in enumerate(zip(cl.image_id, cl.category_id)):
        by_img_cls[(int(im), 0 if cl.agnostic else int(c))].append(k)
    ms = cl.max_score
    out = np.zeros((len(cl), len(offsets)))
    for oi, off in enumerate(offsets):
        for (im, c), ks in by_img_cls.items():
            vid, fi = frames[im]
            nimg = key_to_img.get((vid, fi + off))
            nk = by_img_cls.get((nimg, c)) if nimg is not None else None
            if not nk:
                continue
            M = iou_matrix(cl.box[ks], cl.box[nk])
            best = M.max(1)
            out[ks, oi] = ms[np.array(nk)][M.argmax(1)] * (best >= link_iou)
    return out


def tmc_scores(cl: Clusters, frames: dict[int, tuple[str, int]] | None,
               offsets: tuple[int, ...] = (-2, -1, 1, 2), link_iou: float = 0.3) -> np.ndarray:
    """Final TMC score per cluster (steps 2-3). ``frames=None`` or empty ``offsets`` gives
    the per-frame consensus score ``mean_src_score * n_models``."""
    if frames is None or not offsets:
        return cl.mean_src_score * cl.n_models
    nb = linked_scores(cl, frames, offsets, link_iou)
    return cl.n_models * (cl.mean_src_score + nb.sum(1)) / (1 + len(offsets))


def assign_by_nms(cl: Clusters, scores: np.ndarray, assign_iou: float = 0.5) -> np.ndarray:
    """Boolean keep-mask: class-agnostic NMS per image over scored clusters, so each object
    keeps only its highest-scoring class hypothesis (the ``nms`` class assignment)."""
    keep = np.zeros(len(cl), bool)
    order = np.lexsort((-scores, cl.image_id))
    bounds = np.flatnonzero(np.diff(cl.image_id[order])) + 1
    for idx in np.split(order, bounds):
        M = iou_matrix(cl.box[idx], cl.box[idx])
        alive = np.ones(len(idx), bool)
        for i in range(len(idx)):
            if alive[i]:
                alive[i + 1:] &= M[i, i + 1:] < assign_iou
        keep[idx[alive]] = True
    return keep


def run_tmc(sources: dict[str, list[dict]], frames: dict[int, tuple[str, int]] | None,
            class_assign: str = "none", cluster_iou: float = 0.55, link_iou: float = 0.3,
            offsets: tuple[int, ...] = (-2, -1, 1, 2), assign_iou: float = 0.5) -> tuple[Clusters, np.ndarray]:
    """Full pipeline -> (clusters, scores); clusters removed by ``nms`` assignment get -inf
    and are dropped by to_detections()."""
    if class_assign not in ("none", "nms", "vote"):
        raise ValueError(f"class_assign must be none/nms/vote, got {class_assign!r}")
    cl = cluster(sources, cluster_iou, agnostic=class_assign == "vote")
    sc = tmc_scores(cl, frames, offsets, link_iou)
    if class_assign == "nms":
        sc = np.where(assign_by_nms(cl, sc, assign_iou), sc, -np.inf)
    return cl, sc


def to_detections(cl: Clusters, scores: np.ndarray, top_k: int = 100) -> list[dict]:
    """COCO results list, keeping the top_k clusters per (image, class) -- the same cap
    COCOeval's maxDets=100 applies per image and category."""
    order = np.lexsort((-scores, cl.category_id, cl.image_id))
    out, last, n = [], None, 0
    for k in order:
        key = (cl.image_id[k], cl.category_id[k])
        n = n + 1 if key == last else 1
        last = key
        if n <= top_k and np.isfinite(scores[k]):
            out.append({"image_id": int(cl.image_id[k]), "category_id": int(cl.category_id[k]),
                        "bbox": [float(x) for x in cl.box[k]], "score": float(scores[k])})
    return out


def frames_from_gt(gt_coco: dict) -> dict[int, tuple[str, int]]:
    """image_id -> (video, frame_index), from a merged COCO GT (common.load_eval_core) or
    any COCO-style image list carrying ``video`` and ``frame_index``."""
    return {im["id"]: (im["video"], im["frame_index"]) for im in gt_coco["images"]}


def load_sources(run_dir: Path, names: list[str]) -> dict[str, list[dict]]:
    missing = [n for n in names if not (run_dir / f"{n}_detections.json").exists()]
    if missing:
        raise FileNotFoundError(f"missing sources in {run_dir}: {missing}")
    return {n: json.loads((run_dir / f"{n}_detections.json").read_text()) for n in names}


def check_parity() -> None:
    """Reproduce pilot v2's reported 'fusion' and 'temporally averaged' APs (all16)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    run = REPO_ROOT / "results/zeroshot_ovod/20260718"
    gt_d = json.loads((run / "gt_coco.json").read_text())
    cond = json.loads((run / "image_conditions.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(run / "gt_coco.json"))
    cl = cluster(load_sources(run, SOURCE_SETS["all16"]))
    frames = frames_from_gt(gt_d)
    expected = {("fusion", "surface"): 0.2757, ("fusion", "underwater"): 0.3279, ("fusion", "full"): 0.2544,
                ("tmc", "surface"): 0.2896, ("tmc", "underwater"): 0.3763, ("tmc", "full"): 0.2501}
    ids = sorted(gt.imgs)
    subsets = {"full": ids, "surface": [i for i in ids if not cond[str(i)]["underwater"]],
               "underwater": [i for i in ids if cond[str(i)]["underwater"]]}
    for name, sc in {"fusion": tmc_scores(cl, None), "tmc": tmc_scores(cl, frames)}.items():
        dets = to_detections(cl, sc)
        for s, sub in subsets.items():
            with contextlib.redirect_stdout(io.StringIO()):
                ev = COCOeval(gt, gt.loadRes(dets), "bbox")
                ev.params.imgIds = sub
                ev.evaluate(); ev.accumulate(); ev.summarize()
            got = float(ev.stats[0])
            ok = abs(got - expected[(name, s)]) < 5e-4
            print(f"{name:7s} {s:10s} AP {got:.4f}  pilot {expected[(name, s)]:.4f}  {'OK' if ok else 'MISMATCH'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, help="zero-shot run dir with *_detections.json + gt_coco.json")
    ap.add_argument("--sources", default="all16",
                    help=f"named set {list(SOURCE_SETS)} or comma-separated source names")
    ap.add_argument("--frames-json", type=Path, default=None,
                    help="COCO-style json with images[{id, video, frame_index}]; default: <run-dir>/gt_coco.json")
    ap.add_argument("--cluster-iou", type=float, default=0.55)
    ap.add_argument("--link-iou", type=float, default=0.3)
    ap.add_argument("--window", type=int, default=2, help="temporal half-window in frames (0 = no temporal step)")
    ap.add_argument("--class-assign", choices=["none", "nms", "vote"], default="none",
                    help="none: class-aware hypotheses (pilot); nms / vote: one class per object")
    ap.add_argument("--assign-iou", type=float, default=0.5, help="IoU of the nms class assignment")
    ap.add_argument("--out", type=Path, help="output COCO-results json")
    ap.add_argument("--check-parity", action="store_true")
    args = ap.parse_args()
    if args.check_parity:
        check_parity()
        return
    if not args.run_dir or not args.out:
        ap.error("--run-dir and --out are required (or --check-parity)")

    names = SOURCE_SETS.get(args.sources) or [s.strip() for s in args.sources.split(",")]
    frames = frames_from_gt(json.loads((args.frames_json or args.run_dir / "gt_coco.json").read_text()))
    offsets = tuple(o for o in range(-args.window, args.window + 1) if o != 0)
    cl, sc = run_tmc(load_sources(args.run_dir, names), frames, args.class_assign, args.cluster_iou,
                     args.link_iou, offsets, args.assign_iou)
    dets = to_detections(cl, sc)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dets))
    git = git_hash()
    cfg = {"run_dir": str(args.run_dir), "sources": names, "models": sorted({model_of(n) for n in names}),
           "cluster_iou": args.cluster_iou, "link_iou": args.link_iou, "offsets": list(offsets),
           "class_assign": args.class_assign, "assign_iou": args.assign_iou,
           "n_clusters": len(cl), "n_detections": len(dets), "git_hash": git}
    args.out.with_name(args.out.stem.replace("_detections", "") + "_config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{len(cl)} clusters from {len(names)} sources ({len(cfg['models'])} models) -> {len(dets)} dets -> {args.out}")


if __name__ == "__main__":
    main()
