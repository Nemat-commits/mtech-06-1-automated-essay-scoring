"""Unit & integration tests for Project 06.1 (F1-F4, tolerance, CIs, QWK, 422 failure)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.agreement import compute_agreement_report
from src.fairness.adversarial import perturb_essay
from src.fairness.bias_audit import audit_fairness_gaps


def test_adversarial_perturbations_increase_length_or_change_vocab() -> None:
    base = "This is a good example of an important problem that students use to think about change."
    padded = perturb_essay(base, "discourse_padding")
    repeated = perturb_essay(base, "repeat_filler")
    vocab = perturb_essay(base, "rare_vocab_inflation")
    assert len(padded.split()) > len(base.split()) + 20
    assert len(repeated.split()) > len(base.split()) + 10
    assert "salubrious" in vocab.lower() and "paramount" in vocab.lower()


def test_fairness_audit_detects_simulated_penalty_with_ci() -> None:
    rng = np.random.default_rng(7)
    n = 120
    human = rng.uniform(2.0, 4.5, size=(n, 2))
    profiles = ["standard"] * 60 + ["l2_esl"] * 60
    model = human.copy()
    # Inject a real -0.45 penalty on l2_esl dimension 0
    model[60:, 0] -= 0.45
    model += rng.normal(0.0, 0.05, size=(n, 2))
    rep = audit_fairness_gaps(human, model, profiles, ["cohesion", "grammar"], reference_profile="standard", n_boot=500, seed=7)
    gap0 = rep["gaps_vs_reference"]["l2_esl"]["cohesion"]
    assert gap0["gap"] < -0.35
    assert gap0["significant_penalty"] is True
    assert gap0["ci_low"] < gap0["gap"] < gap0["ci_high"]


def test_qwk_and_within_1_point_exactness() -> None:
    human = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 1]], dtype=float)
    pred = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 1]], dtype=float)
    ag = compute_agreement_report(human, pred, ["cohesion", "grammar"])
    assert ag["macro_qwk"] == pytest.approx(1.0)
    assert ag["macro_within_1_point"] == pytest.approx(1.0)
