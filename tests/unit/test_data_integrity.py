"""Regression tests for the 06.1 fix pass: data integrity, baselines, honest probes.

Covers the defects found in review:
  * text_hash / word_count must verify against the stored text (were computed
    pre-truncation on a different string).
  * No prompt may appear in more than one split (was 43/44 prompts leaked).
  * Trivial baselines are reported alongside model metrics.
  * The counterfactual probe is 4 regex edits, not a dialect simulation.
  * Evidence coverage is explicit and strided, not silently first-10-sentences.
  * Checkpoints load with weights_only=True (save() format is primitives+tensors).
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from src.evaluation.agreement import compute_baseline_report
from src.models.rubric_encoder import RubricScorerBundle
from src.services.aes_service import apply_surface_feature_probe

SAMPLE_CSV = Path("data/sample/ellipse_sample_anon.csv")


def _load_sample() -> list[dict[str, str]]:
    with SAMPLE_CSV.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_shipped_csv_hashes_and_word_counts_verify_exactly() -> None:
    rows = _load_sample()
    assert len(rows) == 900
    for r in rows:
        expected_hash = hashlib.sha256(r["full_text"].encode("utf-8")).hexdigest()
        assert r["text_hash"] == expected_hash, r["id"]
        assert int(r["word_count"]) == len(r["full_text"].split()), r["id"]


def test_shipped_csv_has_no_prompt_leakage_across_splits() -> None:
    rows = _load_sample()
    split_by_prompt: dict[str, set[str]] = {}
    for r in rows:
        split_by_prompt.setdefault(r["prompt_id"], set()).add(r["split"])
    leaked = {p: s for p, s in split_by_prompt.items() if len(s) > 1}
    assert leaked == {}
    counts = {s: sum(1 for r in rows if r["split"] == s) for s in ("train", "val", "test")}
    assert counts == {"train": 635, "val": 145, "test": 120}


def test_shipped_csv_truncation_is_flagged_and_hashes_unique() -> None:
    rows = _load_sample()
    hashes = [r["text_hash"] for r in rows]
    assert len(set(hashes)) == len(hashes)
    for r in rows:
        if int(r["text_truncated"]) == 1:
            assert len(r["full_text"]) == 3500, r["id"]
        else:
            assert len(r["full_text"]) <= 3500, r["id"]


def test_prepare_ellipse_grouped_split_and_post_truncation_hash(tmp_path: Path) -> None:
    from scripts.prepare_ellipse import prepare_ellipse

    raw = tmp_path / "raw.csv"
    # 3 prompts x 4 essays; one essay has CRLF line endings and >3500 chars.
    long_text = "word " * 900  # 4500 chars before strip
    fieldnames = ["full_text", "prompt", "MTLD"] + [
        c for c in ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
    ]
    with raw.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for pi, prompt in enumerate(["Prompt A", "Prompt B", "Prompt C"]):
            for k in range(4):
                text = f"Essay {pi}-{k} " + _filler_text(k)
                if pi == 0 and k == 0:
                    text = long_text + "\r\nsecond line here."
                w.writerow(
                    {
                        "full_text": text,
                        "prompt": prompt,
                        "MTLD": 40.0 + pi + k,
                        "Cohesion": 3.0,
                        "Syntax": 3.0,
                        "Vocabulary": 3.0,
                        "Phraseology": 3.0,
                        "Grammar": 3.0,
                        "Conventions": 3.0,
                    }
                )
    prov = prepare_ellipse(raw, tmp_path / "out", sample_size=12, seed=42)
    assert prov["sample_rows_kept"] == 12

    rows = list(csv.DictReader((tmp_path / "out" / "ellipse_sample_anon.csv").open(encoding="utf-8")))
    # No prompt in more than one split.
    by_prompt: dict[str, set[str]] = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], set()).add(r["split"])
        assert r["text_hash"] == hashlib.sha256(r["full_text"].encode("utf-8")).hexdigest()
        assert int(r["word_count"]) == len(r["full_text"].split())
        assert "\r" not in r["full_text"]
    assert all(len(s) == 1 for s in by_prompt.values())
    truncated = [r for r in rows if r["text_truncated"] == "1"]
    assert len(truncated) == 1 and len(truncated[0]["full_text"]) == 3500


def _filler_text(k: int) -> str:
    return " ".join(["some plain words here."] * (k + 2))


def test_baseline_report_constant_predictors() -> None:
    human = np.array([[1.0, 5.0], [2.0, 4.0], [3.0, 3.0], [4.0, 2.0]], dtype=float)
    train = np.array([[3.0, 3.0], [3.0, 3.0]], dtype=float)
    rep = compute_baseline_report(human, train, ["cohesion", "grammar"])
    mid = rep["scale_midpoint"]["agreement"]
    # Constant 3.0: cohesion errors |3-1|,|3-2|,|3-3|,|3-4| -> within1 = 3/4.
    assert mid["per_dimension"]["cohesion"]["within_1_point"] == pytest.approx(0.75)
    assert mid["per_dimension"]["cohesion"]["mae"] == pytest.approx(1.0)
    assert mid["macro_qwk"] == pytest.approx(0.0)  # constant predictor: QWK 0 by construction
    tm = rep["train_mean"]["agreement"]
    assert tm["per_dimension"]["grammar"]["within_1_point"] == pytest.approx(0.75)


def test_surface_probe_applies_only_the_four_documented_edits() -> None:
    base = "I don't think there are issues. The problem is hard and it doesn't help."
    out = apply_surface_feature_probe(base)
    assert "do not" in out
    assert "there is" in out
    assert "don't help" in out  # doesn't -> don't (capped at 2 replacements)
    # Everything else preserved verbatim (content words untouched).
    assert "I" in out and "think" in out and "issues" in out and "hard" in out


def _fake_bundle() -> RubricScorerBundle:
    bundle = RubricScorerBundle(
        model=object(),  # type: ignore[arg-type]
        tokenizer=None,
        dimensions=["cohesion", "grammar"],
        model_name="fake",
        max_length=512,
    )

    def fake_predict(texts, batch_size=32):  # noqa: ANN001, ANN202
        return np.full((len(texts), 2), 3.0)

    bundle.predict_batch = fake_predict  # type: ignore[method-assign]
    return bundle


def test_evidence_coverage_is_explicit_and_strided() -> None:
    bundle = _fake_bundle()
    many = " ".join(f"Sentence {i} is here." for i in range(50))
    _scores, _evidence, coverage = bundle.score_with_evidence(many)
    assert coverage["total_sentences"] == 50
    assert coverage["probed_sentences"] == 40  # cap, but spread over the whole essay
    assert coverage["probe_sentences_capped"] is True

    few = "One sentence. Two sentences. Three sentences."
    _s, _e, cov2 = bundle.score_with_evidence(few)
    assert cov2 == {
        "total_sentences": 3,
        "probed_sentences": 3,
        "probe_sentences_capped": False,
        "max_probes": 40,
    }


def test_checkpoint_loads_with_weights_only_true(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.models.rubric_encoder as encoder_mod

    ckpt_dir = tmp_path / "model"
    ckpt_dir.mkdir()
    torch.save(
        {
            "state_dict": {"w": torch.zeros(1)},
            "model_name": "fake-backbone",
            "dimensions": ["cohesion", "grammar"],
            "max_length": 512,
            "score_min": 1.0,
            "score_max": 5.0,
        },
        ckpt_dir / "rubric_transformer.pt",
    )

    class FakeModel:
        def __init__(self, model_name: str, dimensions: list[str]) -> None:
            self.model_name = model_name
            self.dimensions = dimensions

        def load_state_dict(self, state: dict) -> None:  # noqa: ANN001
            self.state = state

        def eval(self) -> None:
            pass

    monkeypatch.setattr(encoder_mod, "MultiTaskRubricTransformer", FakeModel)
    monkeypatch.setattr(
        encoder_mod.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, path: object()),
    )
    bundle = RubricScorerBundle.load(ckpt_dir)
    assert bundle.dimensions == ["cohesion", "grammar"]
    assert bundle.max_length == 512
    assert bundle.model_name == "fake-backbone"
