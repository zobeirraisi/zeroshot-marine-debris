"""Score TMC class-assignment variants against SAM3-PCS (paper-A resubmission, CPU only).

Builds the three pre-declared TMC variants of `tmc.py` (``none`` = class-aware hypotheses
as in pilot v2; ``nms`` and ``vote`` = one class per object), plus the per-frame consensus
without temporal averaging, writes their detections to ``--out-dir``, and reports COCO AP per
subset with paired source-group bootstrap intervals against SAM3-PCS (same protocol as
`fusion_variants.py`). All variants are reported; none is selected on these numbers.

Two matchings: ``class-aware`` (standard COCO AP) and ``class-agnostic`` ("debris present":
every method's detections pass class-agnostic NMS at IoU 0.5 and all classes, in GT and
detections, collapse into one). The second isolates localization from class choice.

Usage:
    .venv/bin/python scripts/benchmarks/tmc_eval.py --run-dir results/zeroshot_ovod/20260718 \
        --sources all16 --tag eval_all16
    # FloW-Img external set (stills): no temporal step, groups = FloW source folders
    .venv/bin/python scripts/benchmarks/tmc_eval.py --run-dir results/zeroshot_ovod/flow_v1 \
        --sources all16 --tag flow_all16 --no-temporal
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tmc  # noqa: E402
from bootstrap_ci import CachedEval, ci  # noqa: E402
from ops_metrics import nms_agnostic  # noqa: E402
import fusion_baselines  # noqa: E402

REPO_ROOT = tmc.REPO_ROOT
CATALOG = REPO_ROOT / "data" / "metadata" / "video_catalog.csv"
VARIANTS = {  # name -> (class_assign, temporal)
    "consensus": ("none", False),
    "tmc": ("none", True),
    "tmc+nms": ("nms", True),
    "tmc+vote": ("vote", True),
}
# stills without temporal neighbours (FloW-Img): consensus only, same class assignments
VARIANTS_NO_TEMPORAL = {
    "consensus": ("none", False),
    "consensus+nms": ("nms", False),
    "consensus+vote": ("vote", False),
}


def stem_key(filename: str) -> str:
    """Video stem without a trailing download suffix like " (1)"."""
    return re.sub(r" \(\d+\)$", "", Path(filename).stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "results/zeroshot_ovod/20260718")
    ap.add_argument("--sources", default="all16")
    ap.add_argument("--baseline", default="sam3-pcs")
    ap.add_argument("--tag", default="eval_all16", help="output file prefix")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/tmc")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-temporal", action="store_true",
                    help="stills (e.g. FloW-Img): score the consensus variants without temporal averaging")
    ap.add_argument("--baselines", default="",
                    help=f"comma-separated standard fusion baselines to score too: {fusion_baselines.BASELINES} or 'all'")
    ap.add_argument("--extra", default="",
                    help="comma-separated single-source runs to score as well (e.g. owlv2,grounding-dino)")
    ap.add_argument("--sensitivity", action="store_true",
                    help="also score tmc_sensitivity.py's one-change variants (Array R1; reported, never selected)")
    ap.add_argument("--subsets", default="",
                    help="comma-separated subsets to score (default: all); e.g. heldout,heldout-surface,heldout-underwater,devcore")
    ap.add_argument("--ref", default=None,
                    help="method the paired CIs are computed against (default: --baseline); e.g. tmc")
    args = ap.parse_args()
    variants = VARIANTS_NO_TEMPORAL if args.no_temporal else VARIANTS
    args.out_dir.mkdir(parents=True, exist_ok=True)

    names = tmc.SOURCE_SETS.get(args.sources) or [s.strip() for s in args.sources.split(",")]
    gt_d = json.loads((args.run_dir / "gt_coco.json").read_text())
    cond = json.loads((args.run_dir / "image_conditions.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(args.run_dir / "gt_coco.json"))
    frames = tmc.frames_from_gt(gt_d)
    sources = tmc.load_sources(args.run_dir, names)

    methods = {args.baseline: json.loads((args.run_dir / f"{args.baseline}_detections.json").read_text())}
    for v, (assign, temporal) in variants.items():
        cl, sc = tmc.run_tmc(sources, frames if temporal else None, assign)
        dets = tmc.to_detections(cl, sc)
        (args.out_dir / f"{args.tag}_{v}_detections.json").write_text(json.dumps(dets))
        methods[v] = dets
        print(f"built {v}: {len(dets)} dets", flush=True)
    for e in [x for x in args.extra.split(",") if x]:
        methods[e] = json.loads((args.run_dir / f"{e}_detections.json").read_text())
    baselines = fusion_baselines.BASELINES if args.baselines == "all" else [b for b in args.baselines.split(",") if b]
    if args.no_temporal:
        baselines = [b for b in baselines if "seqnms" not in b]
    sizes = {im["id"]: (im["width"], im["height"]) for im in gt_d["images"]}
    for b in baselines:
        dets = fusion_baselines.build(b, sources, frames, sizes)
        (args.out_dir / f"{args.tag}_{b}_detections.json").write_text(json.dumps(dets))
        methods[b] = dets
        print(f"built baseline {b}: {len(dets)} dets", flush=True)
    if args.sensitivity and not args.no_temporal:
        import tmc_sensitivity
        for name, dets in tmc_sensitivity.build_all(sources, frames, sizes).items():
            methods[name] = dets
            print(f"built sensitivity variant {name}: {len(dets)} dets", flush=True)
    empty = [m for m, d in methods.items() if not d]  # e.g. unanimous voting on FloW-Img: AP 0
    for m in empty:
        print(f"note: {m} has no detections; reported as AP 0", flush=True)
        del methods[m]
    ref = args.ref or args.baseline

    cat = pd.read_csv(CATALOG)
    # stems as the frame folders spell them: the catalog keeps download suffixes such as
    # "<withheld>", whose frames live under the bare stem
    group_of = {stem_key(f): str(g) for f, g in zip(cat["filename"], cat["source_group"])}
    # source_group on the image itself (FloW-Img: its source folder) wins over the catalog lookup
    img_group = {i: im.get("source_group") or group_of.get(im["video"], im["video"]) for i, im in gt.imgs.items()}
    ids = sorted(gt.imgs)
    subsets = {"full": ids, "surface": [i for i in ids if not cond[str(i)]["underwater"]],
               "underwater": [i for i in ids if cond[str(i)]["underwater"]]}
    # 109-video pool: the held-out test set = videos whose source group is not in the
    # development core (eval_core.json), as in the manuscript's split table.
    core_stems = {stem_key(v) for v in json.load(open(REPO_ROOT / "data/metadata/eval_core.json"))["videos"]}
    core_groups = {group_of.get(v, v) for v in core_stems}
    videos = {gt.imgs[i].get("video") for i in ids}
    if videos & core_stems and videos - core_stems:  # a pool run, not the eval core itself
        held = [i for i in ids if img_group[i] not in core_groups]
        subsets.update({"devcore": [i for i in ids if gt.imgs[i]["video"] in core_stems],
                        "heldout": held,
                        "heldout-surface": [i for i in held if not cond[str(i)]["underwater"]],
                        "heldout-underwater": [i for i in held if cond[str(i)]["underwater"]]})
    # stills with a per-image view field (IWHR: close / distant)
    for v in sorted({gt.imgs[i].get("view") for i in ids} - {None}):
        subsets[f"view-{v}"] = [i for i in ids if gt.imgs[i].get("view") == v]
    subsets = {k: v for k, v in subsets.items() if v and (k == "full" or len(v) < len(ids))}
    if args.subsets:
        subsets = {k: v for k, v in subsets.items() if k in args.subsets.split(",")}
    gt_agn_d = {**gt_d, "categories": [{"id": 1, "name": "debris"}],
                "annotations": [{**a, "category_id": 1} for a in gt_d["annotations"]]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt_agn = COCO()
        gt_agn.dataset = gt_agn_d
        gt_agn.createIndex()
    agn = {m: [{**x, "category_id": 1} for x in nms_agnostic([dict(x) for x in d])] for m, d in methods.items()}
    rows = []
    for (matching, G, M), (sname, sub) in [(mm, ss) for mm in (("class-aware", gt, methods),
                                           ("class-agnostic", gt_agn, agn)) for ss in subsets.items()]:
        caches = {}
        for m, d in M.items():
            with contextlib.redirect_stdout(io.StringIO()):
                caches[m] = CachedEval(G, G.loadRes(d), sub)
        by_g = defaultdict(list)
        for i in sub:
            by_g[img_group[i]].append(i)
        keys = sorted(by_g)
        rng = np.random.default_rng(args.seed)
        boot = {m: np.empty(args.n_boot) for m in M}
        for b in range(args.n_boot):
            ms = [i for g in rng.choice(len(keys), len(keys)) for i in by_g[keys[g]]]
            for m, c in caches.items():
                boot[m][b] = c.accumulate(ms)["AP"]
        base = caches[ref].accumulate(sub)["AP"]
        for m, c in caches.items():
            r = c.accumulate(sub)
            lo, hi = ci(boot[m] - boot[ref])
            rows.append({"matching": matching, "subset": sname, "method": m, "AP": round(r["AP"], 4), "AP50": round(r["AP50"], 4),
                         "ref": ref, "dAP": round(r["AP"] - base, 4), "dCI_lo": round(lo, 4), "dCI_hi": round(hi, 4),
                         "n_groups": len(keys)})
    for m in empty:
        for matching in ("class-aware", "class-agnostic"):
            for sname, sub in subsets.items():
                rows.append({"matching": matching, "subset": sname, "method": m, "AP": 0.0, "AP50": 0.0, "ref": ref,
                             "dAP": float("nan"), "dCI_lo": float("nan"), "dCI_hi": float("nan"), "n_groups": None})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(args.out_dir / f"{args.tag}_variants.csv", index=False)
    (args.out_dir / f"{args.tag}_variants.config.json").write_text(json.dumps(
        {**{k: str(v) for k, v in vars(args).items()}, "sources": names, "variants": variants,
         "git_hash": tmc.git_hash()}, indent=1))


if __name__ == "__main__":
    main()
