"""F2: Content-preserving adversarial length & rare-vocabulary perturbations."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.models.rubric_encoder import RubricScorerBundle

FILLER_SENTENCES = [
    "In addition to what was stated above, this point can be considered further in a general way.",
    "Furthermore, it is worth repeating that this topic remains important to mention again.",
    "As noted previously, people continue to discuss this idea from multiple angles.",
    "Moreover, this observation adds extra words without introducing any new evidence.",
]

RARE_VOCAB_MAP = {
    "good": "salubrious",
    "bad": "deleterious",
    "big": "gargantuan",
    "important": "paramount",
    "show": "elucidate",
    "use": "utilize",
    "help": "ameliorate",
    "think": "postulate",
    "change": "metamorphose",
    "problem": "quandary",
}


def perturb_essay(text: str, mode: str) -> str:
    """Apply a content-preserving length or vocabulary perturbation."""
    cleaned = text.strip()
    if mode == "discourse_padding":
        return cleaned + " " + " ".join(FILLER_SENTENCES[:3])
    if mode == "repeat_filler":
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        dup = sents[0] if sents else cleaned
        return cleaned + f" {dup} {dup} {FILLER_SENTENCES[0]}"
    if mode == "rare_vocab_inflation":
        out = cleaned
        for simple, rare in RARE_VOCAB_MAP.items():
            out = re.sub(rf"\b{simple}\b", rare, out, flags=re.IGNORECASE)
        return out
    raise ValueError(f"Unsupported perturbation mode '{mode}'.")


def evaluate_adversarial_controls(
    bundle: RubricScorerBundle,
    essays: list[dict[str, Any]],
    tolerance: float = 0.25,
    modes: tuple[str, ...] = ("discourse_padding", "repeat_filler", "rare_vocab_inflation"),
) -> dict[str, Any]:
    """Check whether content-free length/vocab edits inflate scores beyond tolerance."""
    if not essays:
        return {"tolerance": tolerance, "summary_by_mode": {}, "checks": []}

    base_texts = [e["text"] for e in essays]
    base_preds = bundle.predict_batch(base_texts, batch_size=32)

    summary_by_mode: dict[str, Any] = {}
    sample_checks: list[dict[str, Any]] = []

    for mode in modes:
        pert_texts = [perturb_essay(t, mode) for t in base_texts]
        pert_preds = bundle.predict_batch(pert_texts, batch_size=32)
        deltas = pert_preds - base_preds  # positive delta = score rose unfairly!

        per_dim: dict[str, Any] = {}
        total_violations = 0
        total_pairs = int(deltas.size)
        for d_i, dim in enumerate(bundle.dimensions):
            col = deltas[:, d_i]
            viol = int(np.sum(col > tolerance))
            total_violations += viol
            per_dim[dim] = {
                "mean_delta": round(float(np.mean(col)), 4),
                "max_delta": round(float(np.max(col)), 4),
                "violation_rate": round(viol / max(len(col), 1), 4),
            }
        summary_by_mode[mode] = {
            "mean_delta_overall": round(float(np.mean(deltas)), 4),
            "max_delta_overall": round(float(np.max(deltas)), 4),
            "pass_rate": round(1.0 - (total_violations / max(total_pairs, 1)), 4),
            "violations": total_violations,
            "total_comparisons": total_pairs,
            "per_dimension": per_dim,
        }
        # Record compact sample rows for DB persistence / UI display.
        for idx in range(min(15, len(essays))):
            for d_i, dim in enumerate(bundle.dimensions):
                dv = float(deltas[idx, d_i])
                sample_checks.append(
                    {
                        "essay_id": essays[idx]["id"],
                        "perturbation_type": mode,
                        "dimension": dim,
                        "base_score": round(float(base_preds[idx, d_i]), 3),
                        "perturbed_score": round(float(pert_preds[idx, d_i]), 3),
                        "delta": round(dv, 4),
                        "within_tolerance": bool(dv <= tolerance),
                    }
                )

    return {
        "tolerance": tolerance,
        "essays_checked": len(essays),
        "summary_by_mode": summary_by_mode,
        "sample_checks": sample_checks,
    }
