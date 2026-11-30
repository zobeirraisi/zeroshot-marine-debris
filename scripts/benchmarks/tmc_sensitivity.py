"""TMC sensitivity variants for the Array R1 revision (R1.1 / R1.4), CPU only.

Every variant changes ONE element of TMC as fixed on the development core (cluster IoU 0.55,
link IoU 0.3, window +-2 frames, zero padding, score = n_detectors x mean source score). They
are reported as a sensitivity analysis on the held-out set, never used to re-select TMC.

  tmc-w1 / tmc-w3 / tmc-w4   window +-1 / +-3 / +-4 frames (tmc-w0 = per-frame consensus)
  tmc-causal                 past frames only (t-2, t-1): what an online system can use
  tmc-link0.1 ... 0.5        link IoU
  tmc-padmean                average over the linked neighbours that exist (no zero padding)
  tmc-nocount                drop the n_detectors factor (temporal mean of the mean score)
  tmc-nsources               count sources instead of distinct detectors (differs from TMC
                             only when a detector contributes several prompt sets)
  wbf+temporal               WBF per frame, then TMC's temporal window on the WBF scores
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tmc  # noqa: E402
import fusion_baselines  # noqa: E402

W2 = (-2, -1, 1, 2)


def _score(cl, frames, offsets=W2, link_iou=0.3, pad="zero", count="models"):
    n = {"models": cl.n_models, "sources": (cl.per_src > 0).sum(1), "none": 1}[count]
    if not offsets:
        return n * cl.mean_src_score
    nb = tmc.linked_scores(cl, frames, offsets, link_iou)
    if pad == "zero":
        return n * (cl.mean_src_score + nb.sum(1)) / (1 + len(offsets))
    return n * (cl.mean_src_score + nb.sum(1)) / (1 + (nb > 0).sum(1))


def wbf_temporal(sources, frames, sizes, offsets=W2, link_iou=0.3) -> list[dict]:
    d = fusion_baselines.wbf(sources, sizes)
    cl = tmc.Clusters(np.array([x["image_id"] for x in d]), np.array([x["category_id"] for x in d]),
                      np.array([x["bbox"] for x in d], dtype=float).reshape(-1, 4),
                      np.array([x["score"] for x in d]).reshape(-1, 1), ["wbf"])
    nb = tmc.linked_scores(cl, frames, offsets, link_iou)
    return tmc.to_detections(cl, (cl.max_score + nb.sum(1)) / (1 + len(offsets)))


def build_all(sources, frames, sizes) -> dict[str, list[dict]]:
    cl = tmc.cluster(sources)  # class-aware clusters, as the main "tmc" variant
    specs = {
        "tmc-w1": dict(offsets=(-1, 1)), "tmc-w3": dict(offsets=(-3, -2, -1, 1, 2, 3)),
        "tmc-w4": dict(offsets=(-4, -3, -2, -1, 1, 2, 3, 4)), "tmc-causal": dict(offsets=(-2, -1)),
        **{f"tmc-link{v}": dict(link_iou=v) for v in (0.1, 0.2, 0.4, 0.5)},
        "tmc-padmean": dict(pad="mean"), "tmc-nocount": dict(count="none"),
        "tmc-nsources": dict(count="sources"),
    }
    out = {name: tmc.to_detections(cl, _score(cl, frames, **kw)) for name, kw in specs.items()}
    out["wbf+temporal"] = wbf_temporal(sources, frames, sizes)
    return out
