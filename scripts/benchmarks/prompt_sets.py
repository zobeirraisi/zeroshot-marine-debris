"""Prompt-set definitions for the paper-A prompt-sensitivity ablation.

The baseline benchmark (run_zeroshot.py, common.class_prompts) queries every detector
with a single canonical prompt per taxonomy class -- the class name with underscores
replaced by spaces. That keeps the four architectures directly comparable but leaves
open the reviewer-raised question of how much of the measured performance is a property
of the *phrasing* rather than of the model: CLIP-style detectors (OWL-ViT/OWLv2) are
conventionally deployed with an ensemble of prompt templates per class, and the
low-texture-contrast classes this benchmark finds universally hard (wood/metal/foam)
are exactly the ones where a bare noun ("wood debris") may be a poor description of
what is actually in frame.

Four prompt sets, all applied uniformly across all four detectors:

canonical  the baseline: one bare class-name prompt per class.
marine     one prompt per class, each canonical prompt placed in an explicit aquatic
           context ("<class> floating in the water"). Tests whether naming the domain
           helps a model that was pretrained on generic web imagery ground the concept.
ensemble   three phrasings per class (canonical, an aquatic-context variant, and a
           hand-written synonym/hypernym), each issued as a separate query and all
           detections mapped back to the same class. This is the standard CLIP-style
           prompt ensemble, and it is also the ablation the tiling diagnosis
           (REPORT.md SS4.5) predicts should *hurt* rare classes: like tiling, it
           multiplies the number of queries evaluated per frame and therefore the
           corpus-wide false-positive volume, which a 24-instance class such as `tire`
           has no true-positive pool to absorb.
negative   the canonical class prompts plus explicit background/distractor prompts
           (water, foam, wave, glint, boat, person, ...) whose detections are dropped
           before scoring. The hypothesis is that giving the model a place to put the
           water-texture and human-object responses documented in the qualitative
           failure analysis will absorb them, rather than having them emitted under a
           debris label.

Every prompt is issued under a *unique key*, because the detector wrappers map results
back to a category either by list index (ultralytics) or by the returned label string
(transformers pipelines); duplicate texts across classes would make that mapping
ambiguous. `build_prompt_set` therefore returns both the key->text mapping the
detectors consume and the key->category mapping the caller uses to fold results back
(a None category means "drop this detection", used for the negative prompts).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import taxonomy_classes  # noqa: E402

PROMPT_SETS = ("canonical", "marine", "ensemble", "negative")

# Aquatic-context template applied mechanically to every canonical prompt, so the
# `marine` set stays reproducible and free of per-class hand tuning.
MARINE_TEMPLATE = "{} floating in the water"

# Third phrasing per class for the `ensemble` set: a synonym or hypernym a
# non-specialist would plausibly use. Written once, applied to every model.
ENSEMBLE_SYNONYMS = {
    "plastic_bottle": "plastic water bottle",
    "plastic_bag": "crumpled plastic bag",
    "plastic_cup": "disposable cup",
    "food_wrapper": "snack packaging",
    "foam_styrofoam": "styrofoam block",
    "tire": "rubber car tire",
    "can": "aluminum beverage can",
    "glass_bottle": "glass drink bottle",
    "fishing_net_rope": "tangled fishing net",
    "wood_debris": "piece of driftwood",
    "metal_debris": "rusty scrap metal",
    "cloth": "piece of fabric",
    "other_trash": "piece of litter",
}

# Background and distractor concepts for the `negative` set. These are the surfaces and
# objects the qualitative failure analysis found absorbing false positives under debris
# labels: water texture and glint (glare_miss figure), foam, and human-made non-debris
# objects such as clothing, gear, and boats (foam_styrofoam_miss figure).
NEGATIVE_PROMPTS = [
    "water",
    "ocean wave",
    "sea foam",
    "sunlight reflection on water",
    "ripples on the water surface",
    "rock",
    "sand",
    "boat",
    "person",
    "clothing",
    "fish",
    "seaweed",
]


def canonical_text(class_name: str) -> str:
    return class_name.replace("_", " ")


def build_prompt_set(prompt_set: str) -> tuple[dict[str, str], dict[str, str | None]]:
    """Return (key -> prompt text, key -> category name or None).

    A None category marks a prompt whose detections are discarded before scoring (the
    `negative` set's background prompts); every other key folds back onto a taxonomy
    class, with several keys per class in the `ensemble` set.
    """
    if prompt_set not in PROMPT_SETS:
        raise ValueError(f"unknown prompt set {prompt_set!r}, choose from {PROMPT_SETS}")

    classes = [c["name"] for c in taxonomy_classes()]
    prompts: dict[str, str] = {}
    key_to_class: dict[str, str | None] = {}

    for name in classes:
        if prompt_set == "canonical" or prompt_set == "negative":
            texts = [canonical_text(name)]
        elif prompt_set == "marine":
            texts = [MARINE_TEMPLATE.format(canonical_text(name))]
        else:  # ensemble
            texts = [
                canonical_text(name),
                MARINE_TEMPLATE.format(canonical_text(name)),
                ENSEMBLE_SYNONYMS[name],
            ]
        for i, text in enumerate(texts):
            key = name if len(texts) == 1 else f"{name}#{i}"
            prompts[key] = text
            key_to_class[key] = name

    if prompt_set == "negative":
        for i, text in enumerate(NEGATIVE_PROMPTS):
            key = f"__neg{i}"
            prompts[key] = text
            key_to_class[key] = None

    _assert_unique_texts(prompts)
    return prompts, key_to_class


def _assert_unique_texts(prompts: dict[str, str]) -> None:
    """Detector wrappers map a returned label string back to a key; duplicate texts
    would make that mapping ambiguous and silently misattribute detections."""
    seen: dict[str, str] = {}
    for key, text in prompts.items():
        if text in seen:
            raise ValueError(f"duplicate prompt text {text!r} for keys {seen[text]!r} and {key!r}")
        seen[text] = key


if __name__ == "__main__":
    for ps in PROMPT_SETS:
        prompts, key_to_class = build_prompt_set(ps)
        n_drop = sum(1 for v in key_to_class.values() if v is None)
        print(f"\n=== {ps}: {len(prompts)} prompts ({n_drop} negative/discarded) ===")
        for key, text in prompts.items():
            print(f"  {key:22s} -> {text!r}  [{key_to_class[key]}]")
