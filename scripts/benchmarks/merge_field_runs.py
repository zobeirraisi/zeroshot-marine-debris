#!/usr/bin/env python3
"""Merge the field-test detections of the debris sessions (run ``field_v1``) and the debris-free
sessions (run ``field_clean_v1``, recorded 2026-11-07) into one run dir that ``field_eval.py``
reads. Both runs index the same manifest (``data/field_chabahar/field_images.json``; the
debris-free sessions were appended, so the ids of field_v1 are unchanged) and their image ids
are disjoint, so a merge is a concatenation per source file. Every ``*_detections.json`` must
exist in both runs.

Usage:
    .venv/bin/python scripts/benchmarks/merge_field_runs.py \\
        --runs results/zeroshot_ovod/field_v1 results/zeroshot_ovod/field_clean_v1 \\
        --out results/zeroshot_ovod/field_v2
    .venv/bin/python scripts/benchmarks/field_eval.py --run-dir results/zeroshot_ovod/field_v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    names = [sorted(p.name for p in r.glob("*_detections.json")) for r in a.runs]
    if any(n != names[0] for n in names):
        raise SystemExit(f"detection files differ between runs: {names}")
    a.out.mkdir(parents=True, exist_ok=True)
    for name in names[0]:
        merged, seen = [], set()
        for r in a.runs:
            dets = json.loads((r / name).read_text())
            ids = {d["image_id"] for d in dets}
            if ids & seen:
                raise SystemExit(f"{name}: image ids overlap between runs")
            seen |= ids
            merged += dets
        (a.out / name).write_text(json.dumps(merged))
        print(f"{name}: {len(merged)} detections")
    (a.out / "merged_from.json").write_text(json.dumps([str(r) for r in a.runs], indent=1))


if __name__ == "__main__":
    main()
