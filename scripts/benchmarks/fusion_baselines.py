"""Standard training-free ways to combine several detectors' outputs, as baselines for TMC.

All work on the same stored detections TMC fuses (one list per source = detector x prompt
set) and use their published default parameters; nothing here is tuned on our data.

* ``pool-nms``   concatenate every source and apply per-class NMS (IoU 0.5) -- the
                 "affirmative" strategy of Casado-Garcia & Heras (2020), and how ROVI (2025)
                 merges Grounding DINO / OV-DINO / YOLO-World / OWLv2 boxes.
* ``wbf``        Weighted Boxes Fusion (Solovyev et al. 2021; ``ensemble_boxes``), IoU 0.55,
                 conf_type ``avg``, equal source weights.
* ``vote-consensus`` / ``vote-unanimous``  Casado-Garcia & Heras's stricter strategies: keep a
                 box cluster only when at least half / all of the *detectors* fired in it
                 (prompt variants of one detector count once, as in TMC), scored by the
                 mean source score.
* ``wbf+seqnms`` WBF per frame, then Seq-NMS rescoring (Han et al. 2016) -- the usual
                 "fuse, then link over time" pipeline.
* ``consensus+seqnms``  TMC's per-frame consensus followed by Seq-NMS instead of TMC's
                 temporal window, isolating the temporal step.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tmc  # noqa: E402
from temporal_ensemble import seq_nms_rescore  # noqa: E402

BASELINES = ["pool-nms", "wbf", "vote-consensus", "vote-unanimous", "wbf+seqnms", "consensus+seqnms"]


def _cap(dets: list[dict], top_k: int = 100) -> list[dict]:
    """Keep the top_k detections per (image, class), like tmc.to_detections / COCOeval."""
    by = defaultdict(list)
    for d in dets:
        by[(d["image_id"], d["category_id"])].append(d)
    out = []
    for v in by.values():
        out.extend(sorted(v, key=lambda d: -d["score"])[:top_k])
    return out


def pool_nms(sources: dict[str, list[dict]], iou: float = 0.5) -> list[dict]:
    dets = [d for v in sources.values() for d in v]
    if not dets:
        return []
    b = torch.tensor([d["bbox"] for d in dets], dtype=torch.float64)
    b[:, 2:] += b[:, :2]
    s = torch.tensor([d["score"] for d in dets], dtype=torch.float64)
    # one NMS group per (image, class)
    keys = {k: i for i, k in enumerate({(d["image_id"], d["category_id"]) for d in dets})}
    g = torch.tensor([keys[(d["image_id"], d["category_id"])] for d in dets])
    keep = batched_nms(b, s, g, iou).tolist()
    return _cap([dict(dets[i]) for i in keep])


def wbf(sources: dict[str, list[dict]], sizes: dict[int, tuple[int, int]], iou: float = 0.55) -> list[dict]:
    from ensemble_boxes import weighted_boxes_fusion

    names = list(sources)
    per_img = defaultdict(lambda: [[] for _ in names])
    for si, n in enumerate(names):
        for d in sources[n]:
            per_img[d["image_id"]][si].append(d)
    out = []
    for im, lists in per_img.items():
        w, h = sizes[im]
        boxes, scores, labels = [], [], []
        for lst in lists:
            a = np.array([d["bbox"] for d in lst], dtype=float).reshape(-1, 4)
            xyxy = np.stack([a[:, 0] / w, a[:, 1] / h, (a[:, 0] + a[:, 2]) / w, (a[:, 1] + a[:, 3]) / h], 1)
            boxes.append(np.clip(xyxy, 0, 1).tolist())
            scores.append([d["score"] for d in lst])
            labels.append([d["category_id"] for d in lst])
        fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, iou_thr=iou, skip_box_thr=0.0, conf_type="avg")
        for (x1, y1, x2, y2), s, c in zip(fb, fs, fl):
            out.append({"image_id": im, "category_id": int(c), "score": float(s),
                        "bbox": [x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h]})
    return _cap(out)


def vote(cl: tmc.Clusters, rule: str) -> list[dict]:
    n_det = len({tmc.model_of(s) for s in cl.sources})
    need = int(np.ceil(n_det / 2)) if rule == "consensus" else n_det
    scores = np.where(cl.n_models >= need, cl.mean_src_score, -np.inf)
    return tmc.to_detections(cl, scores)


def build(name: str, sources: dict[str, list[dict]], frames: dict[int, tuple[str, int]],
          sizes: dict[int, tuple[int, int]]) -> list[dict]:
    if name == "pool-nms":
        return pool_nms(sources)
    if name == "wbf":
        return wbf(sources, sizes)
    if name in ("vote-consensus", "vote-unanimous"):
        return vote(tmc.cluster(sources), name.split("-")[1])
    if name == "wbf+seqnms":
        return seq_nms_rescore(wbf(sources, sizes), frames)[0]
    if name == "consensus+seqnms":
        cl, sc = tmc.run_tmc(sources, None, "none")
        return seq_nms_rescore(tmc.to_detections(cl, sc), frames)[0]
    raise ValueError(f"unknown baseline {name!r}; choose from {BASELINES}")
