"""Complementary metrics and per-condition analysis for the Array R1 revision (R2.2, R2.3, R2.6).

Part A (``--part metrics``): the full COCO summary (AP, AP50, AP75, AP small/medium/large,
AR@1/10/100, AR by size) plus the best class-agnostic F1 at IoU 0.5, per method and subset,
in both matchings. Size bins are COCO's absolute pixel areas (32^2, 96^2).

Part B (``--part conditions``): class-agnostic AP of every method on held-out images grouped
by the catalog's condition tags (lighting, sea state, scene, density, viewpoint), with a
95% source-group bootstrap interval on the paired difference to ``--ref``. Values seen in
fewer than ``--min-groups`` source groups are reported without an interval.

Nothing here selects a method or a parameter; it describes fixed methods.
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
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_ci import CachedEval, ci  # noqa: E402
from ops_metrics import nms_agnostic  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
STATS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
         "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def make_coco(d: dict) -> COCO:
    c = COCO()
    c.dataset = d
    quiet(c.createIndex)
    return c


def subsets_of(gt_d: dict, cond: dict) -> tuple[dict[str, list[int]], dict[int, str]]:
    cat = pd.read_csv(REPO / "data/metadata/video_catalog.csv")
    stem = lambda f: re.sub(r" \(\d+\)$", "", Path(f).stem)  # noqa: E731
    gov = {stem(f): str(g) for f, g in zip(cat["filename"], cat["source_group"])}
    vid = {im["id"]: im["video"] for im in gt_d["images"]}
    grp = {i: gov.get(v, v) for i, v in vid.items()}
    core = {stem(v) for v in json.load(open(REPO / "data/metadata/eval_core.json"))["videos"]}
    core_g = {gov.get(v, v) for v in core}
    held = [i for i in sorted(vid) if grp[i] not in core_g]
    return ({"devcore": [i for i in sorted(vid) if vid[i] in core], "heldout": held,
             "heldout-surface": [i for i in held if not cond[str(i)]["underwater"]],
             "heldout-underwater": [i for i in held if cond[str(i)]["underwater"]]}, grp)


def load_methods(run_dir: Path, specs: list[str]) -> dict[str, list[dict]]:
    out = {}
    for s in specs:
        name, _, path = s.partition("=")
        p = Path(path) if path else run_dir / f"{name}_detections.json"
        out[name] = json.loads(p.read_text())
    return out


def best_f1(ev: COCOeval) -> float:
    p = ev.eval["precision"][0, :, 0, 0, -1]  # IoU 0.5, all recall thresholds, cat 0, area all, maxDets 100
    r = ev.params.recThrs
    ok = p > -1
    f = 2 * p[ok] * r[ok] / np.maximum(p[ok] + r[ok], 1e-9)
    return float(f.max()) if f.size else 0.0


def part_metrics(gt, gt_agn, methods, agn, subsets) -> pd.DataFrame:
    rows = []
    for matching, G, M in (("class-aware", gt, methods), ("class-agnostic", gt_agn, agn)):
        for m, d in M.items():
            dt = quiet(G.loadRes, d) if d else None
            for s, ids in subsets.items():
                ev = COCOeval(G, dt, "bbox")
                ev.params.imgIds = ids
                quiet(ev.evaluate); quiet(ev.accumulate); quiet(ev.summarize)
                row = {"matching": matching, "subset": s, "method": m,
                       **{k: round(float(v), 4) for k, v in zip(STATS, ev.stats)}}
                if matching == "class-agnostic":
                    row["best_F1@0.5"] = round(best_f1(ev), 4)
                rows.append(row)
        print("metrics done:", matching, flush=True)
    return pd.DataFrame(rows)


def part_conditions(gt_agn, agn, cond, held, grp, ref, n_boot, seed, min_groups) -> pd.DataFrame:
    norm = {"river_mouth": "river-mouth"}
    tags = {
        "lighting": lambda c: c["lighting"], "sea_state": lambda c: c["sea_state"],
        "scene": lambda c: norm.get(c["scene"], c["scene"]), "density": lambda c: c["density"],
        "viewpoint": lambda c: c["viewpoint"],
    }
    caches = {m: quiet(CachedEval, gt_agn, quiet(gt_agn.loadRes, d), held) for m, d in agn.items()}
    rows = []
    rng = np.random.default_rng(seed)
    for tag, f in tags.items():
        by_val = defaultdict(list)
        for i in held:
            by_val[f(cond[str(i)])].append(i)
        for val, ids in sorted(by_val.items()):
            by_g = defaultdict(list)
            for i in ids:
                by_g[grp[i]].append(i)
            keys = sorted(by_g)
            n_inst = sum(len(gt_agn.getAnnIds(imgIds=[i])) for i in ids)
            boot = None
            if len(keys) >= min_groups:
                boot = {m: np.empty(n_boot) for m in caches}
                for b in range(n_boot):
                    ms = [i for g in rng.choice(len(keys), len(keys)) for i in by_g[keys[g]]]
                    for m, c in caches.items():
                        boot[m][b] = c.accumulate(ms)["AP"]
            base = caches[ref].accumulate(ids)["AP"]
            for m, c in caches.items():
                ap = c.accumulate(ids)["AP"]
                lo, hi = ci(boot[m] - boot[ref]) if boot is not None else (np.nan, np.nan)
                rows.append({"tag": tag, "value": val, "method": m, "AP": round(ap, 4),
                             "ref": ref, "dAP": round(ap - base, 4), "dCI_lo": round(lo, 4), "dCI_hi": round(hi, 4),
                             "n_images": len(ids), "n_groups": len(keys), "n_instances": n_inst})
        print("conditions done:", tag, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, default=REPO / "results/zeroshot_ovod/pool_v1")
    ap.add_argument("--methods", nargs="+", required=True,
                    help="source names in --run-dir, or name=path/to/detections.json")
    ap.add_argument("--part", choices=["metrics", "conditions", "both"], default="both")
    ap.add_argument("--ref", default="sam3-pcs-1008")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-groups", type=int, default=3)
    ap.add_argument("--out-prefix", type=Path, required=True)
    args = ap.parse_args()

    gt_d = json.loads((args.run_dir / "gt_coco.json").read_text())
    cond = json.loads((args.run_dir / "image_conditions.json").read_text())
    gt = make_coco(gt_d)
    gt_agn = make_coco({**gt_d, "categories": [{"id": 1, "name": "debris"}],
                        "annotations": [{**a, "category_id": 1} for a in gt_d["annotations"]]})
    methods = load_methods(args.run_dir, args.methods)
    agn = {m: [{**x, "category_id": 1} for x in nms_agnostic([dict(x) for x in d])] for m, d in methods.items()}
    subsets, grp = subsets_of(gt_d, cond)
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    if args.part in ("metrics", "both"):
        res = part_metrics(gt, gt_agn, methods, agn, subsets)
        res.to_csv(f"{args.out_prefix}_coco_metrics.csv", index=False)
        print(res.to_string(index=False))
    if args.part in ("conditions", "both"):
        res = part_conditions(gt_agn, agn, cond, subsets["heldout"], grp, args.ref,
                              args.n_boot, args.seed, args.min_groups)
        res.to_csv(f"{args.out_prefix}_conditions.csv", index=False)
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
