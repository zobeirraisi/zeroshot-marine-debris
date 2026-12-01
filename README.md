# Zero-shot detection of floating marine debris in video

Code for **Open-vocabulary detection of floating marine debris in video: a held-out benchmark and practical guide**
(Z. Raisi, *Array* 33, 101538, 2027).

[Paper](https://doi.org/10.1016/j.array.2026.101538) ·
[Data and detections (Zenodo)](https://doi.org/10.5281/zenodo.23533543)

We benchmark seven open-vocabulary detectors (Grounding DINO, OWLv2, LLMDet, MM-Grounding-DINO, SAM 3, YOLO-World,
YOLOE) zero-shot on video of floating and underwater debris, with a test set of videos from unseen source groups,
two external datasets (IWHR, FloW), and a fixed-camera field test in Chabahar Bay, Iran. **Temporal multi-model
consensus (TMC)** is a training-free committee that fuses four detectors by counting how many of them find each
object across adjacent frames.

## Installation

```bash
git clone https://github.com/zobeirraisi/zeroshot-marine-debris.git
cd zeroshot-marine-debris
python -m venv .venv && source .venv/bin/activate     # Python 3.12
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

All fusion and scoring scripts run on the CPU from stored detections; a GPU is needed only to run the detectors.

## Data

Download every file of the [Zenodo record](https://doi.org/10.5281/zenodo.23533543), extract all zip files into
one folder, and lay it out for the scripts:

```bash
python setup_from_zenodo.py /path/to/zenodo_extracted              # everything (~10 GB unpacked)
python setup_from_zenodo.py /path/to/zenodo_extracted --runs pool \
       --only sam3-pcs,sam3-pcs-1008px-chunk7,owlv2,grounding-dino,yolo-world   # just the TMC inputs
```

This writes `data/metadata/` (development core, taxonomy, video catalog), `data/field_chabahar/` (field labels and
frame manifest) and `results/zeroshot_ovod/<run>/` (ground truth and per-frame detections). Source videos are not
redistributed; `scripts/release/fetch_web_clips.py` rebuilds the clips whose source URL is listed in the
manifest. Some source clips do not permit any dataset use, so the release covers 90 of the 109 pool videos, and
recomputed numbers differ slightly from the paper's.

## Reproducing the main results

```bash
B=scripts/benchmarks; RD=results/zeroshot_ovod/pool_v1; T=results/tmc

# Committees vs. single detectors (TMC, WBF, pooled NMS, voting; source-group bootstrap intervals)
python $B/tmc_eval.py --run-dir $RD --sources sam3-pcs,owlv2,grounding-dino,yolo-world --baseline sam3-pcs \
       --baselines all --extra owlv2,grounding-dino --ref tmc --tag pool_canon4_baselines --out-dir $T
python $B/tmc_eval.py --run-dir $RD --sources sam3-pcs-1008px-chunk7,owlv2,grounding-dino,yolo-world \
       --baseline sam3-pcs-1008px-chunk7 --extra sam3-pcs --tag pool_canon4r1008_vs_sam3_1008 --out-dir $T
python $B/tmc_eval.py --run-dir $RD --sources sam3-pcs-1008px-chunk7,owlv2,grounding-dino,yolo-world \
       --baseline sam3-pcs-1008px-chunk7 --baselines all --extra sam3-pcs --sensitivity --ref tmc \
       --subsets devcore,heldout,heldout-surface,heldout-underwater --tag r1_tuned_fusion_sens --out-dir results/revision_r1

# Operating points and false alarms per minute
python $B/ops_metrics.py --run-dir $RD --dets sam3-pcs sam3-pcs-1008px-chunk7 owlv2 \
       $T/pool_canon4_baselines_tmc_detections.json $T/pool_canon4_baselines_wbf_detections.json \
       $T/pool_canon4r1008_vs_sam3_1008_tmc_detections.json --out results/ops_metrics/pool_sam3_1008.csv
python $B/recall_vs_fa.py --methods sam3-pcs-1008=$RD/sam3-pcs-1008px-chunk7_detections.json sam3-pcs owlv2 \
       wbf=$T/pool_canon4_baselines_wbf_detections.json tmc=$T/pool_canon4_baselines_tmc_detections.json \
       tmc-tuned=$T/pool_canon4r1008_vs_sam3_1008_tmc_detections.json \
       wbf-tuned=results/revision_r1/r1_tuned_fusion_sens_wbf_detections.json \
       --budgets 5,10,20,40,80,100 --ref sam3-pcs-1008 --out-prefix results/recall_vs_fa

# Field test (Chabahar); needs the three tmc_eval runs above
python $B/field_eval.py --run-dir results/zeroshot_ovod/field_v1 --out-dir results/field
```

`tmc_eval.py` writes the fused detections that `ops_metrics.py`, `recall_vs_fa.py` and `field_eval.py` read.
Every table in the Zenodo record has a `*.config.json` / `config.yaml` with its exact arguments.
Running the detectors themselves: `scripts/benchmarks/run_zeroshot.py` (needs the video frames).

| Script | Paper |
|---|---|
| `run_zeroshot.py` | per-frame detections of every detector and prompt set |
| `tmc.py`, `tmc_eval.py`, `fusion_baselines.py` | TMC and fusion baselines (Tables 6-8) |
| `ops_metrics.py`, `recall_vs_fa.py` | operating points, recall vs. false alarms (Tables 10-11) |
| `r1_extra_metrics.py` | COCO metrics and scene conditions (Table 12) |
| `bench_cost.py`, `fusion_cost.py` | runtime (Table 2) |
| `student_pilot.py` | pseudo-label students (Table 13) |
| `field_eval.py` | Chabahar field test |

## Citation

```bibtex
@article{raisi2026openvocab,
  title   = {Open-vocabulary detection of floating marine debris in video: a held-out benchmark and practical guide},
  author  = {Raisi, Zobeir},
  journal = {Array},
  volume  = {33},
  pages   = {101538},
  year    = {2027},
  doi     = {10.1016/j.array.2026.101538}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). Data on Zenodo: CC BY 4.0. Deep-sea clips are credited to JAMSTEC (J-EDI).
