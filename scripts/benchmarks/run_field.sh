#!/usr/bin/env bash
# Chabahar field test (paper A, Array R1, reviewer 1.3, work package G3): the four committee
# detectors (canonical prompts) plus SAM3-PCS at 1008 px on the field inference frames
# (5-frame bursts around each hand-labeled frame; field_chabahar.py). Same models, prompts
# and settings as the IWHR run (run_iwhr.sh); nothing is tuned on this footage.
# Run from the repo root on an RTX 3090 machine:  bash scripts/benchmarks/run_field.sh
set -u
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
PY=.venv/bin/python
# Debris-free sessions (2026-11-07) run separately into their own run dir:
#   RUN_ID=field_clean_v1 CORE=field_clean ... bash scripts/benchmarks/run_field.sh
R="--core ${CORE:-field} --run-id ${RUN_ID:-field_v1}"
fail=0
$PY scripts/benchmarks/run_zeroshot.py $R --model sam3-pcs --imgsz 1008 --max-prompts-per-call 7 || { echo "FAILED sam3-pcs 1008"; fail=1; }
for m in yolo-world sam3-pcs owlv2 grounding-dino; do
  $PY scripts/benchmarks/run_zeroshot.py $R --model $m || { echo "FAILED $m"; fail=1; }
done
exit $fail
