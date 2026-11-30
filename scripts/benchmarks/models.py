"""Zero-shot OVOD detector wrappers for the paper-A benchmark (PLAN.md W4-5).

Every detector exposes the same interface so run_zeroshot.py can swap models freely:

    detector = build_detector(name, conf=0.1, device=0)
    dets = detector.detect(image_bgr, prompts)   # prompts: dict[category_name -> text]
    # dets: list[{"category_name": str, "score": float, "bbox": [x, y, w, h]}]  (xywh, pixels)

conf is intentionally low (0.1 default) -- COCOeval sweeps score thresholds itself via
PR curves, so under-thresholding at inference time (and over-generating boxes) costs
nothing at eval time but under-thresholding would silently cap recall.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def sam3_weights() -> str:
    """SAM3 checkpoint: $SAM3_WEIGHTS if set, else facebook/sam3's sam3.pt from the local HF
    cache (the original /mnt/.../SAM3/sam3.pt copy is gone; same release, and the cache blob
    is named by its sha256, so the file is checkable against the Hub)."""
    if os.environ.get("SAM3_WEIGHTS"):
        return os.environ["SAM3_WEIGHTS"]
    from huggingface_hub import hf_hub_download

    return hf_hub_download("facebook/sam3", "sam3.pt", local_files_only=True)


class Detector:
    name: str

    def detect(self, image_bgr: np.ndarray, prompts: dict[str, str]) -> list[dict]:
        raise NotImplementedError


class YOLOWorldDetector(Detector):
    name = "yolo-world"

    def __init__(self, conf: float = 0.1, device: int | str = 0, weights: str | None = None):
        from ultralytics import YOLO

        if weights is None:
            weights_dir = Path(__file__).resolve().parents[2] / "weights"
            weights_dir.mkdir(exist_ok=True)
            weights = str(weights_dir / "yolov8s-worldv2.pt")
        self.model = YOLO(weights)
        self.model.to(device)
        self.conf = conf
        self._classes_set: list[str] | None = None

    def detect(self, image_bgr: np.ndarray, prompts: dict[str, str]) -> list[dict]:
        import torch

        names = list(prompts.keys())
        texts = list(prompts.values())
        if self._classes_set != texts:
            self.model.set_classes(texts)
            self._classes_set = texts
        result = self.model.predict(image_bgr, conf=self.conf, verbose=False)[0]
        return _results_to_dets(result, names)


class SAM3PCSDetector(Detector):
    """SAM3 Promptable Concept Segmentation, used as a box detector (bbox of the
    predicted mask) so it's directly comparable to the other three OVOD models on
    detection AP; mask AP is a possible follow-up ablation, not needed for the core table."""

    name = "sam3-pcs"

    # SAM 3's grounding cross-attention scales with the number of concept prompts, and at
    # imgsz 728 a single call with the 39-prompt ensemble set asks for an 8.5 GiB softmax
    # and exceeds the 4090's 24 GB. Prompt sets longer than this are therefore issued in
    # chunks and their detections concatenated. The chunk size is the largest verified to
    # fit, so every prompt set that can go in one call still does: the 13-prompt baseline,
    # the 13-prompt marine set, and the 25-prompt negative set are all unsplit and remain
    # directly comparable to the originally published run; only the 39-prompt ensemble set
    # is split. Caveat worth stating in the paper rather than hiding: SAM 3 enforces
    # non-overlap between concepts *within* a call, so chunking relaxes that constraint
    # across chunk boundaries and can leave more mutually overlapping boxes than a single
    # call would. Lowering imgsz for these runs was the alternative and was rejected
    # because it would have confounded the prompt-set comparison with a resolution change.
    MAX_PROMPTS_PER_CALL = 25

    def __init__(self, conf: float = 0.1, device: int | str = 0, imgsz: int = 728,
                  max_prompts_per_call: int | None = None):
        from ultralytics.models.sam.predict import SAM3SemanticPredictor

        self.predictor = SAM3SemanticPredictor(
            overrides=dict(model=sam3_weights(), imgsz=imgsz, conf=conf, save=False, verbose=False, device=device)
        )
        self.max_prompts_per_call = max_prompts_per_call or self.MAX_PROMPTS_PER_CALL

    def detect(self, image_bgr: np.ndarray, prompts: dict[str, str]) -> list[dict]:
        import torch

        names = list(prompts.keys())
        texts = list(prompts.values())
        step = self.max_prompts_per_call
        dets: list[dict] = []
        multi_chunk = len(texts) > step
        start = 0
        while start < len(texts):
            chunk_names = names[start:start + step]
            self.predictor.set_prompts({"text": texts[start:start + step]})
            try:
                result = self.predictor(source=image_bgr)[0]
            except torch.OutOfMemoryError:
                # e.g. 1008 px on a large frame: halve the chunk for the rest of the run
                # (the final value is recorded in the run config) and retry this chunk.
                if step == 1:
                    raise
                torch.cuda.empty_cache()
                step = self.max_prompts_per_call = max(step // 2, 1)
                print(f"  SAM3 OOM: retrying with {step} prompts per call")
                continue
            dets.extend(_results_to_dets(result, chunk_names))
            start += len(chunk_names)
            if multi_chunk or len(texts) > step:
                # A 25-prompt set fits comfortably in one call, but two sequential calls
                # OOMed anyway: the allocator held ~6.6 GB reserved-but-unallocated after
                # the first chunk, so the second chunk's attention softmax could not find
                # a contiguous block. Releasing the cache between chunks costs a little
                # throughput and makes the chunked path actually usable.
                import torch
                torch.cuda.empty_cache()
        return dets


def _results_to_dets(result, names: list[str]) -> list[dict]:
    """Shared postprocessing for ultralytics-style Results objects (YOLO-World, SAM3)."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    dets = []
    for (x1, y1, x2, y2), score, c in zip(xyxy, conf, cls):
        if c < 0 or c >= len(names):
            continue
        dets.append({
            "category_name": names[c],
            "score": float(score),
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
        })
    return dets


class _HFZeroShotDetector(Detector):
    """Shared wrapper for transformers `zero-shot-object-detection` pipelines
    (Grounding DINO, OWLv2). Both take PIL images + free-text candidate_labels and
    return the label string verbatim, so map back through the prompt->name reverse dict."""

    model_id: str

    def __init__(self, conf: float = 0.1, device: int | str = 0, weights: str | None = None):
        from transformers import pipeline

        # weights = an alternative HF model id of the same family (e.g. the base/large
        # checkpoint), so run_zeroshot.py's --weights/--weights-tag cover model size too.
        self.pipe = pipeline("zero-shot-object-detection", model=weights or self.model_id, device=device)
        self.conf = conf

    def detect(self, image_bgr: np.ndarray, prompts: dict[str, str]) -> list[dict]:
        """Same computation as ``self.pipe(image, candidate_labels=..., threshold=conf)``, but
        the image is preprocessed once instead of once per label. The pipeline runs one
        forward pass per label, re-running the (CPU-bound) image processor each time; that
        made Grounding DINO / OWLv2 CPU-bound on 1080p frames. Inputs, the per-label forward,
        CPU post-processing and integer box truncation all follow the transformers 5.13 /
        4.57 pipeline, so the output is identical (`check_hf_fastpath.py`)."""
        import torch
        from PIL import Image
        from transformers.modeling_outputs import BaseModelOutput

        pipe = self.pipe
        text_to_name = {v: k for k, v in prompts.items()}
        image = Image.fromarray(np.ascontiguousarray(image_bgr[:, :, ::-1]))
        target_size = torch.tensor([[image.height, image.width]], dtype=torch.int32)
        image_features = pipe.image_processor(image, return_tensors="pt").to(pipe.dtype)
        image_features = {k: v.to(pipe.device) for k, v in image_features.items()}
        results = []
        with torch.no_grad():
            for label in prompts.values():
                text_inputs = {k: v.to(pipe.device) for k, v in pipe.tokenizer(label, return_tensors="pt").items()}
                out = pipe.model(**text_inputs, **image_features)
                out = BaseModelOutput({k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in out.items()})
                post = pipe.image_processor.post_process_object_detection(
                    outputs=out, threshold=self.conf, target_sizes=target_size)[0]
                for index in post["scores"].nonzero():
                    x1, y1, x2, y2 = post["boxes"][index][0].int().tolist()
                    results.append((post["scores"][index].item(), label, x1, y1, x2, y2))
        results.sort(key=lambda r: r[0], reverse=True)  # stable, as the pipeline's sorted()
        return [{
            "category_name": text_to_name.get(label, label),
            "score": float(score),
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
        } for score, label, x1, y1, x2, y2 in results]

    def detect_pipeline(self, image_bgr: np.ndarray, prompts: dict[str, str]) -> list[dict]:
        """Reference path through the transformers pipeline (parity checks only)."""
        from PIL import Image

        text_to_name = {v: k for k, v in prompts.items()}
        image_rgb = image_bgr[:, :, ::-1]
        image = Image.fromarray(image_rgb)
        preds = self.pipe(image, candidate_labels=list(prompts.values()), threshold=self.conf)
        dets = []
        for p in preds:
            box = p["box"]
            x1, y1, x2, y2 = box["xmin"], box["ymin"], box["xmax"], box["ymax"]
            dets.append({
                "category_name": text_to_name.get(p["label"], p["label"]),
                "score": float(p["score"]),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            })
        return dets


class GroundingDINODetector(_HFZeroShotDetector):
    name = "grounding-dino"
    model_id = "IDEA-Research/grounding-dino-tiny"


class OWLv2Detector(_HFZeroShotDetector):
    name = "owlv2"
    model_id = "google/owlv2-base-patch16-ensemble"


class MMGroundingDINODetector(_HFZeroShotDetector):
    """MM-Grounding-DINO (OpenMMLab's open re-training of Grounding DINO, Apache-2.0),
    loaded through the same transformers pipeline as Grounding DINO."""

    name = "mm-grounding-dino"
    model_id = "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det"


class LLMDetDetector(_HFZeroShotDetector):
    """LLMDet (CVPR 2025): MM-Grounding-DINO architecture co-trained with an LLM
    captioning objective; HF checkpoints use the mm-grounding-dino model type."""

    name = "llmdet"
    model_id = "iSEE-Laboratory/llmdet_tiny"


class YOLOEDetector(Detector):
    """YOLOE (2025) with text prompts -- the recent real-time open-vocabulary family R4
    asked for. Segmentation checkpoint used as a box detector, like SAM3-PCS."""

    name = "yoloe"

    def __init__(self, conf: float = 0.1, device: int | str = 0, weights: str | None = None,
                  imgsz: int = 640):
        from ultralytics import YOLOE

        if weights is None:
            weights_dir = Path(__file__).resolve().parents[2] / "weights"
            weights_dir.mkdir(exist_ok=True)
            weights = str(weights_dir / "yoloe-26l-seg.pt")
        self.model = YOLOE(weights)
        self.device, self.conf, self.imgsz = device, conf, imgsz
        self._classes_set: list[str] | None = None

    def detect(self, image_bgr: np.ndarray, prompts: dict[str, str]) -> list[dict]:
        import torch

        names = list(prompts.keys())
        texts = list(prompts.values())
        if self._classes_set != texts:
            self.model.set_classes(texts)
            self._classes_set = texts
        result = self.model.predict(image_bgr, conf=self.conf, imgsz=self.imgsz, device=self.device,
                                    verbose=False)[0]
        return _results_to_dets(result, names)


class TiledDetector(Detector):
    """SAHI-style overlapping-tile inference wrapped around any base Detector: slice
    the frame into fixed-size overlapping tiles, run the base detector on each tile
    (plus once on the full frame, to keep large-object recall), offset tile-local boxes
    back to full-image coordinates, and merge everything with class-aware NMS or NMM.

    This is the PLAN.md Gate-G3 "simple fix" -- OVOD models are evaluated at whatever
    fixed input resolution they downsample to internally, so small/distant trash in the
    30-70px range (the dominant scale on these water-surface clips) gets sub-pixel after
    resize; tiling keeps each object's on-tile pixel footprint close to native resolution.

    fusion="nms" (the original attempt, results/zeroshot_ovod/20260718/REPORT.md §4.1-4.2):
    plain torchvision NMS discards every box but the highest-scoring one in an overlap
    cluster, so a large object sliced across two tiles -- where neither tile sees a clean
    full view -- keeps only one incomplete fragment. fusion="nmm" uses SAHI's own greedy
    Non-Maximum-Merging (sahi.postprocess.combine.GreedyNMMPostprocess): overlapping boxes
    are *unioned* into one box spanning both, which is the actual fix that large-object
    tile fragmentation needs (§4.2's root-cause finding) -- NMS was never going to solve it.
    """

    def __init__(self, base: Detector, slice_wh: tuple[int, int] = (640, 640),
                 overlap: float = 0.2, nms_iou: float = 0.5, merge_full_image: bool = True,
                 fusion: str = "nms"):
        if fusion not in ("nms", "nmm"):
            raise ValueError(f"fusion must be 'nms' or 'nmm', got {fusion!r}")
        self.base = base
        self.slice_wh = slice_wh
        self.overlap = overlap
        self.nms_iou = nms_iou
        self.merge_full_image = merge_full_image
        self.fusion = fusion
        self.name = f"{base.name}+tiled" if fusion == "nms" else f"{base.name}+tiled-nmm"

    def detect(self, image_bgr: np.ndarray, prompts: dict[str, str]) -> list[dict]:
        from sahi.slicing import slice_image

        all_dets = list(self.base.detect(image_bgr, prompts)) if self.merge_full_image else []

        h, w = image_bgr.shape[:2]
        if h <= self.slice_wh[1] and w <= self.slice_wh[0]:
            return all_dets  # frame already smaller than one tile; nothing to gain from slicing

        sliced = slice_image(
            image_bgr, slice_height=self.slice_wh[1], slice_width=self.slice_wh[0],
            overlap_height_ratio=self.overlap, overlap_width_ratio=self.overlap,
            auto_slice_resolution=False,
        )
        for tile, (x0, y0) in zip(sliced.images, sliced.starting_pixels):
            for det in self.base.detect(tile, prompts):
                bx, by, bw, bh = det["bbox"]
                all_dets.append({**det, "bbox": [bx + x0, by + y0, bw, bh]})

        merge = _nmm_merge if self.fusion == "nmm" else _nms_merge
        return merge(all_dets, self.nms_iou)


def _nms_merge(dets: list[dict], iou_thresh: float) -> list[dict]:
    """Class-aware NMS across all tile + full-image detections (torchvision.ops.nms,
    offsetting boxes per class so cross-class overlaps never suppress each other)."""
    if not dets:
        return dets
    import torch
    import torchvision

    names = sorted({d["category_name"] for d in dets})
    name_idx = {n: i for i, n in enumerate(names)}
    boxes_xyxy = torch.tensor([
        [d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in dets
    ], dtype=torch.float32)
    scores = torch.tensor([d["score"] for d in dets], dtype=torch.float32)
    class_offset = torch.tensor([name_idx[d["category_name"]] for d in dets], dtype=torch.float32) * 100000.0
    offset_boxes = boxes_xyxy + class_offset[:, None]
    keep = torchvision.ops.nms(offset_boxes, scores, iou_thresh)
    return [dets[i] for i in keep.tolist()]


def _nmm_merge(dets: list[dict], iou_thresh: float) -> list[dict]:
    """Class-aware Greedy Non-Maximum-Merging (sahi.postprocess.combine): overlapping
    boxes get unioned into one box (+ max score, + higher-scored box's category) instead
    of the loser being discarded outright -- the fix for large-object tile fragmentation
    that plain NMS structurally cannot provide (see TiledDetector docstring)."""
    if not dets:
        return dets
    from sahi.postprocess.combine import GreedyNMMPostprocess
    from sahi.prediction import ObjectPrediction

    names = sorted({d["category_name"] for d in dets})
    name_idx = {n: i for i, n in enumerate(names)}
    predictions = [
        ObjectPrediction(
            bbox=[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]],
            category_id=name_idx[d["category_name"]],
            category_name=d["category_name"],
            score=d["score"],
        )
        for d in dets
    ]
    postprocess = GreedyNMMPostprocess(match_threshold=iou_thresh, match_metric="IOU", class_agnostic=False)
    merged = postprocess(predictions)
    return [
        {
            "category_name": p.category.name,
            "score": float(p.score.value),
            "bbox": [p.bbox.minx, p.bbox.miny, p.bbox.maxx - p.bbox.minx, p.bbox.maxy - p.bbox.miny],
        }
        for p in merged
    ]


DETECTORS = {
    "yolo-world": YOLOWorldDetector,
    "grounding-dino": GroundingDINODetector,
    "owlv2": OWLv2Detector,
    "sam3-pcs": SAM3PCSDetector,
    # added for the paper-A resubmission (R4: "add a recent family")
    "mm-grounding-dino": MMGroundingDINODetector,
    "llmdet": LLMDetDetector,
    "yoloe": YOLOEDetector,
}
# the four detectors of the submitted paper; run_zeroshot.py --all keeps meaning these
ORIGINAL_DETECTORS = ["yolo-world", "grounding-dino", "owlv2", "sam3-pcs"]


def build_detector(name: str, tiled: bool = False, slice_wh: tuple[int, int] = (640, 640),
                    fusion: str = "nms", overlap: float = 0.2, **kwargs) -> Detector:
    if name not in DETECTORS:
        raise ValueError(f"unknown detector {name!r}, choose from {list(DETECTORS)}")
    base = DETECTORS[name](**kwargs)
    if not tiled:
        return base
    return TiledDetector(base, slice_wh=slice_wh, fusion=fusion, overlap=overlap)
