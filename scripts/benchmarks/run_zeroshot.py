#!/usr/bin/env python3
"""Zero-shot OVOD inference over the paper-A eval core (PLAN.md W4-5, Gate G3).

Runs one detector (Grounding DINO, OWLv2, YOLO-World, or SAM3-PCS) over every
annotated frame in `data/metadata/eval_core.json`, using one canonical text prompt
per taxonomy class (common.class_prompts()). Writes COCO-results-format detections
plus a run config (YAML + git hash, per CLAUDE.md §7) to
`results/zeroshot_ovod/<run_id>/`.

One model per process (run once per --model, or use --all to loop as subprocesses)
so GPU memory/state from one model can't leak into the next -- same reasoning as
batch_preannotate.py's per-video SAM3 subprocess isolation.

Usage:
    .venv/bin/python scripts/benchmarks/run_zeroshot.py --model yolo-world
    .venv/bin/python scripts/benchmarks/run_zeroshot.py --all
    .venv/bin/python scripts/benchmarks/run_zeroshot.py --all --run-id 20260719
    # resubmission: whole 109-video pool, SAM3 at 1008 px
    .venv/bin/python scripts/benchmarks/run_zeroshot.py --core pool --run-id pool_v1 \
        --model sam3-pcs --imgsz 1008
    # external set: FloW-Img test (800 inland-water stills)
    .venv/bin/python scripts/benchmarks/run_zeroshot.py --core flow --run-id flow_v1 --model owlv2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # models already cached; avoids the
# httpx-client-closed failure mode seen when a network call is interrupted mid-run.

import cv2  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, class_prompts, load_eval_core  # noqa: E402
from models import DETECTORS, ORIGINAL_DETECTORS, build_detector  # noqa: E402
from prompt_sets import PROMPT_SETS, build_prompt_set  # noqa: E402

RESULTS = REPO_ROOT / "results" / "zeroshot_ovod"


def git_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def gpu_name(device: str) -> str:
    """Name of the GPU a run used, so reported s/frame can be tied to hardware."""
    import torch

    if not torch.cuda.is_available() or not device.isdigit():
        return "cpu"
    return torch.cuda.get_device_name(int(device))


def transformers_version() -> str:
    import transformers

    return transformers.__version__


def run_name(model_name: str, tiled: bool, fusion: str, slice_size: int, prompt_set: str,
              conf: float, weights_tag: str | None, overlap: float = 0.2, imgsz: int | None = None,
              max_prompts_per_call: int | None = None) -> str:
    """Output basename encoding every dimension an ablation can vary, so a run never
    silently overwrites another variant's detections. The baseline sweep (canonical
    prompts, conf 0.1, default weights, untiled) keeps its original bare model name so
    the already-published tables and figures keep resolving."""
    name = model_name
    if weights_tag:
        name += f"-{weights_tag}"
    if imgsz:
        name += f"-{imgsz}px"
    if max_prompts_per_call:
        name += f"-chunk{max_prompts_per_call}"
    if tiled:
        name += "-tiled-nmm" if fusion == "nmm" else "-tiled"
        if slice_size != 640:
            name += f"{slice_size}"
        if overlap != 0.2:
            name += f"-ov{overlap:g}"
    if prompt_set != "canonical":
        name += f"+p-{prompt_set}"
    if conf != 0.1:
        name += f"+conf{conf:g}"
    return name


def run_one_model(model_name: str, run_dir: Path, conf: float, underwater: str, force: bool,
                   limit: int | None = None, tiled: bool = False, slice_size: int = 640,
                   fusion: str = "nms", prompt_set: str = "canonical", overlap: float = 0.2,
                   weights: str | None = None, weights_tag: str | None = None,
                   core: str = "eval", imgsz: int | None = None, device: str = "0",
                   max_prompts_per_call: int | None = None) -> None:
    out_name = run_name(model_name, tiled, fusion, slice_size, prompt_set, conf, weights_tag, overlap, imgsz,
                        max_prompts_per_call)
    out_path = run_dir / f"{out_name}_detections.json"
    if out_path.exists() and not force:
        print(f"skip {out_name}: {out_path} already exists (use --force to rerun)")
        return

    gt = load_eval_core(underwater=underwater, core=core)
    if prompt_set == "canonical":
        prompts = class_prompts()
        key_to_class: dict[str, str | None] = {k: k for k in prompts}
    else:
        prompts, key_to_class = build_prompt_set(prompt_set)
    images = gt["coco"]["images"]
    if limit:  # evenly spaced across videos, so a throughput probe sees every resolution
        images = images[::max(len(images) // limit, 1)][:limit]

    print(f"=== {out_name}: {len(images)} frames, {len(prompts)} prompts ({prompt_set}) ===")
    build_kwargs = {"conf": conf, "device": int(device) if device.isdigit() else device}
    if weights:
        build_kwargs["weights"] = weights
    if imgsz:
        build_kwargs["imgsz"] = imgsz
    if max_prompts_per_call:
        build_kwargs["max_prompts_per_call"] = max_prompts_per_call
    detector = build_detector(model_name, tiled=tiled, slice_wh=(slice_size, slice_size),
                               fusion=fusion, overlap=overlap, **build_kwargs)

    name_to_id = {c["name"]: c["id"] for c in gt["coco"]["categories"]}
    detections = []
    n_dropped_negative = 0
    t0 = time.time()
    for i, im_info in enumerate(images, 1):
        frame_path = gt["video_frame_paths"][im_info["id"]]
        frame = cv2.imread(str(frame_path))
        if frame is None:
            print(f"  WARNING: unreadable frame {frame_path}, skipping")
            continue
        for det in detector.detect(frame, prompts):
            category = key_to_class.get(det["category_name"])
            if category is None:
                # a `negative` set background prompt fired: discard before scoring --
                # absorbing these responses is the point of including the prompt.
                n_dropped_negative += 1
                continue
            detections.append({
                "image_id": im_info["id"],
                "category_id": name_to_id[category],
                "bbox": det["bbox"],
                "score": det["score"],
            })
        if i % 200 == 0 or i == len(images):
            elapsed = time.time() - t0
            print(f"  [{i}/{len(images)}] {elapsed:.0f}s elapsed, {len(detections)} dets so far")

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(detections, f)
    elapsed = time.time() - t0
    sec_per_frame = elapsed / max(len(images), 1)
    print(f"throughput: {sec_per_frame:.3f} s/frame ({len(images)} frames, {elapsed:.0f} s, model load excluded)")
    print(f"wrote {len(detections)} detections -> {out_path}"
          + (f" ({n_dropped_negative} negative-prompt detections discarded)" if n_dropped_negative else ""))

    # config.yaml (written by write_run_metadata) only captures the base sweep's
    # settings; an ablation invocation's tiled/fusion/slice-size/prompt-set params are
    # otherwise never recorded anywhere, which violates CLAUDE.md §7's "every experiment
    # gets a YAML config" rule. A per-output config alongside it closes that gap without
    # touching the base run's config.yaml.
    # Pool runs always get one: their throughput is a reported compute cost (R4).
    if out_name != model_name or core != "eval":
        import yaml
        ablation_config = {
            "run_id": run_dir.name, "git_hash": git_hash(), "model": model_name,
            "output_name": out_name, "conf": conf, "underwater": underwater,
            "prompt_set": prompt_set, "prompts": prompts, "tiled": tiled,
            "slice_size": slice_size, "overlap": overlap, "fusion": fusion,
            "weights": weights, "limit": limit, "core": core, "imgsz": imgsz,
            "n_frames": len(images), "sec_per_frame": round(sec_per_frame, 4),
            "gpu": gpu_name(device),  # pool runs are split across the 4090 and an RTX 3090 machine
            # MM-GDINO / LLMDet run under transformers 4.57.1 (.venv-tf457): the 5.13 port
            # returns wrong boxes for all four checkpoints (COCO cats check, 2026-10-15)
            "transformers": transformers_version(),
            "n_detections": len(detections),
            "n_dropped_negative": n_dropped_negative,
            # SAM3 only: prompts per call actually used (chunking halves on OOM)
            "max_prompts_per_call": getattr(detector, "max_prompts_per_call", None),
            "requested_max_prompts_per_call": max_prompts_per_call,
        }
        with open(run_dir / f"{out_name}_config.yaml", "w") as f:
            yaml.safe_dump(ablation_config, f, sort_keys=False)


def write_run_metadata(run_dir: Path, config: dict, underwater: str, force: bool, core: str = "eval") -> None:
    """GT/config are shared and deterministic across models in a run; only (re)write
    them if missing so an ablation invocation on an existing run-id can't clobber the
    original run's recorded model list."""
    import yaml
    config_path = run_dir / "config.yaml"
    if not config_path.exists() or force:
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)

    gt_path = run_dir / "gt_coco.json"
    conditions_path = run_dir / "image_conditions.json"
    if not gt_path.exists() or not conditions_path.exists():
        gt = load_eval_core(underwater=underwater, core=core)
        with open(gt_path, "w") as f:
            json.dump(gt["coco"], f)
        with open(conditions_path, "w") as f:
            json.dump(gt["image_conditions"], f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(DETECTORS), help="single model to run")
    ap.add_argument("--all", action="store_true", help="run the 4 original models as isolated subprocesses")
    ap.add_argument("--core", choices=["eval", "pool", "flow", "iwhr", "field", "field_clean"], default="eval",
                     help="eval: the 30-video eval core (submitted paper A); pool: all 109 annotated videos; "
                          "flow: FloW-Img test split (external, class-agnostic only)")
    ap.add_argument("--device", default="0", help="CUDA index, or 'cpu' for install/smoke checks")
    ap.add_argument("--imgsz", type=int, default=None,
                     help="inference resolution for sam3-pcs / yoloe (SAM3 resolution sweep); default: model default")
    ap.add_argument("--max-prompts-per-call", type=int, default=None,
                    help="SAM3-PCS: split prompt sets into calls of at most N prompts (needed at 1008 px)")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--underwater", choices=["include", "exclude", "only"], default="include")
    ap.add_argument("--run-id", default=None, help="default: today's date (YYYYMMDD)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="debug/timing: N evenly spaced frames per model")
    ap.add_argument("--tiled", action="store_true", help="wrap the model in SAHI-style tiled inference (Gate G3 ablation)")
    ap.add_argument("--slice-size", type=int, default=640, help="tile side length in px, used with --tiled")
    ap.add_argument("--fusion", choices=["nms", "nmm"], default="nms",
                     help="tile-merge strategy with --tiled: plain NMS (discard) vs SAHI greedy NMM (union-merge)")
    ap.add_argument("--overlap", type=float, default=0.2, help="tile overlap ratio, used with --tiled")
    ap.add_argument("--prompt-set", choices=list(PROMPT_SETS), default="canonical",
                     help="prompt-sensitivity ablation: canonical (baseline) / marine / ensemble / negative")
    ap.add_argument("--weights", default=None,
                     help="override the detector's default checkpoint (e.g. a larger YOLO-World variant)")
    ap.add_argument("--weights-tag", default=None,
                     help="short label for --weights, used in the output filename (e.g. 'x' for yolov8x-worldv2)")
    args = ap.parse_args()

    if args.weights and not args.weights_tag:
        ap.error("--weights requires --weights-tag so the output filename stays distinguishable")

    if not args.model and not args.all:
        ap.error("pass --model NAME or --all")

    run_id = args.run_id or date.today().strftime("%Y%m%d")
    run_dir = RESULTS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "run_id": run_id,
        "git_hash": git_hash(),
        "conf": args.conf,
        "underwater": args.underwater,
        "prompts": class_prompts(),
        "models": ORIGINAL_DETECTORS if args.all else [args.model],
        "core": args.core,
    }
    write_run_metadata(run_dir, config, args.underwater, args.force, args.core)

    if args.all:
        for model_name in ORIGINAL_DETECTORS:
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--model", model_name, "--conf", str(args.conf),
                "--underwater", args.underwater, "--run-id", run_id, "--core", args.core,
            ]
            if args.force:
                cmd.append("--force")
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            if args.tiled:
                cmd += ["--tiled", "--slice-size", str(args.slice_size), "--fusion", args.fusion,
                        "--overlap", str(args.overlap)]
            cmd += ["--prompt-set", args.prompt_set]
            print(f"\n>>> subprocess: {' '.join(cmd)}")
            proc = subprocess.run(cmd, cwd=REPO_ROOT)
            if proc.returncode != 0:
                print(f"!!! {model_name} FAILED (exit {proc.returncode}), continuing with remaining models")
    else:
        run_one_model(args.model, run_dir, args.conf, args.underwater, args.force, args.limit,
                       args.tiled, args.slice_size, args.fusion, args.prompt_set, args.overlap,
                       args.weights, args.weights_tag, args.core, args.imgsz, args.device,
                       args.max_prompts_per_call)


if __name__ == "__main__":
    main()
