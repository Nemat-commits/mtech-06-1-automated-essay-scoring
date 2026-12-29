"""Application service for Project 06.1 (scoring, F2 adversarial, F3 bias audit, F4 agreement)."""

from __future__ import annotations

import csv
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import delete, desc, func, select
from sqlalchemy.orm import Session

from src.core.config import Settings
from src.core.db_models import (
    AdversarialCheck,
    Essay,
    EvaluationReport,
    HumanScore,
    ModelScore,
)
from src.core.errors import (
    EssayValidationError,
    ModelNotReadyError,
    ResourceNotFoundError,
)
from src.core.security import sha256_text
from src.evaluation.agreement import (
    compute_agreement_report,
    compute_baseline_report,
    render_all_plots,
)
from src.fairness.adversarial import evaluate_adversarial_controls, perturb_essay
from src.fairness.bias_audit import audit_fairness_gaps
from src.models.rubric_encoder import (
    DEFAULT_DIMENSIONS,
    RubricScorerBundle,
    train_rubric_model,
)

MIN_ESSAY_WORDS = 15
MAX_ESSAY_WORDS = 2000


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def apply_surface_feature_probe(text: str) -> str:
    """Counterfactual surface-feature variant: 4 regex substitutions, content preserved.

    Substitutions: "the X is" -> "X be" (x2), "don't" -> "do not", "doesn't" ->
    "don't" (x2), "there are" -> "there is" (x2). This probes sensitivity to a
    handful of surface edits only; it is NOT a dialect or L2 simulation and must
    not be reported as one.
    """
    s = text
    # Light documented ESL/dialectal surface substitutions (article simplification / verb-agreement style).
    s = re.sub(r"\bthe ([a-z]+) is\b", r"\1 be", s, flags=re.IGNORECASE, count=2)
    s = re.sub(r"\bdon't\b", "do not", s, flags=re.IGNORECASE)
    s = re.sub(r"\bdoesn't\b", "don't", s, flags=re.IGNORECASE, count=2)
    s = re.sub(r"\bthere are\b", "there is", s, flags=re.IGNORECASE, count=2)
    return s


# Backwards-compatible alias (pre-fix name overstated what the probe does).
apply_dialect_l2_surface_probe = apply_surface_feature_probe


class AESService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.artifacts_dir = settings.artifacts_dir
        self._model_dir = self.artifacts_dir / "model"
        self._lock = threading.RLock()
        self._bundle: RubricScorerBundle | None = None
        self._version: str | None = None

    def load_if_available(self, session: Session) -> bool:
        if (self._model_dir / "rubric_transformer.pt").exists():
            with self._lock:
                self._bundle = RubricScorerBundle.load(self._model_dir)
                latest = session.scalar(
                    select(EvaluationReport)
                    .order_by(desc(EvaluationReport.created_at))
                    .limit(1)
                )
                self._version = latest.model_version if latest else "bert-tiny-loaded"
            return True
        return False

    def ensure_loaded(self, session: Session) -> tuple[str, RubricScorerBundle]:
        with self._lock:
            if self._bundle is None:
                if not self.load_if_available(session):
                    raise ModelNotReadyError(
                        "Model not trained yet. Run POST /api/v1/train or bootstrap.py."
                    )
            assert self._bundle is not None
            return (self._version or "bert-tiny-v1"), self._bundle

    def validate_essay_text(self, text: str) -> int:
        words = [w for w in text.strip().split() if w]
        if len(words) < MIN_ESSAY_WORDS:
            raise EssayValidationError(
                f"Essay must contain at least {MIN_ESSAY_WORDS} words for reliable rubric scoring (got {len(words)}).",
                details={"word_count": len(words), "min_words": MIN_ESSAY_WORDS},
            )
        if len(words) > MAX_ESSAY_WORDS:
            raise EssayValidationError(
                f"Essay exceeds maximum length of {MAX_ESSAY_WORDS} words (got {len(words)}).",
                details={"word_count": len(words), "max_words": MAX_ESSAY_WORDS},
            )
        return len(words)

    def seed_from_csv(self, session: Session) -> dict[str, int]:
        if int(session.scalar(select(func.count(Essay.id))) or 0) > 0:
            return {
                "already_seeded": 1,
                "essays": int(session.scalar(select(func.count(Essay.id))) or 0),
            }
        csv_path = self.settings.data_sample_dir / "ellipse_sample_anon.csv"
        if not csv_path.exists():
            raise ResourceNotFoundError(f"Prepared sample missing: {csv_path}")
        dims = list(DEFAULT_DIMENSIONS)
        count = 0
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                session.add(
                    Essay(
                        id=row["id"],
                        prompt_id=row["prompt_id"],
                        text_hash=row["text_hash"],
                        language_profile=row["language_profile"],
                        text_excerpt=row["full_text"][:500],
                        full_text=row["full_text"],
                        word_count=int(row["word_count"]),
                        split=row["split"],
                    )
                )
                for dim in dims:
                    session.add(
                        HumanScore(
                            essay_id=row["id"],
                            grader_id="ELLIPSE-HUMAN-PANEL",
                            dimension=dim,
                            score=float(row[dim]),
                        )
                    )
                count += 1
        session.commit()
        return {"already_seeded": 0, "essays": count}

    def _load_split_arrays(
        self, session: Session, split: str, dims: list[str]
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        essays = list(
            session.scalars(
                select(Essay).where(Essay.split == split).order_by(Essay.id)
            ).all()
        )
        if not essays:
            return [], np.zeros((0, len(dims)), dtype=np.float32)
        e_ids = [e.id for e in essays]
        hs_rows = session.scalars(
            select(HumanScore).where(HumanScore.essay_id.in_(e_ids))
        ).all()
        hs_map: dict[tuple[str, str], list[float]] = {}
        for h in hs_rows:
            hs_map.setdefault((h.essay_id, h.dimension), []).append(h.score)
        kept: list[dict[str, Any]] = []
        mat: list[list[float]] = []
        for e in essays:
            vals = []
            ok = True
            for d in dims:
                sc = hs_map.get((e.id, d))
                if not sc:
                    ok = False
                    break
                vals.append(float(np.mean(sc)))
            essay_text = e.full_text or e.text_excerpt
            if ok and essay_text:
                kept.append(
                    {
                        "id": e.id,
                        "text": essay_text,
                        "language_profile": e.language_profile,
                        "prompt_id": e.prompt_id,
                    }
                )
                mat.append(vals)
        return kept, np.array(mat, dtype=np.float32)

    def train_and_evaluate(
        self,
        session: Session,
        epochs: int = 4,
        batch_size: int = 16,
        lr: float = 3e-4,
        tolerance: float = 0.25,
    ) -> dict[str, Any]:
        dims = list(DEFAULT_DIMENSIONS)
        tr_e, tr_y = self._load_split_arrays(session, "train", dims)
        va_e, va_y = self._load_split_arrays(session, "val", dims)
        te_e, te_y = self._load_split_arrays(session, "test", dims)
        if len(tr_e) < 10 or len(te_e) < 5:
            raise ResourceNotFoundError(
                "Insufficient essays in train/test splits to train transformer."
            )

        tr_texts = [e["text"] for e in tr_e]
        va_texts = [e["text"] for e in va_e]
        te_texts = [e["text"] for e in te_e]
        adv_train_pairs = [perturb_essay(t, "discourse_padding") for t in tr_texts[:16]]

        bundle, history = train_rubric_model(
            train_texts=tr_texts,
            train_targets=tr_y,
            val_texts=va_texts,
            val_targets=va_y,
            dimensions=dims,
            model_name=self.settings.hf_model_name,
            max_length=self.settings.max_seq_length,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=self.settings.random_seed,
            length_invariance_texts=adv_train_pairs,
        )
        version = f"bert-tiny-mt-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        bundle.save(self._model_dir)
        with self._lock:
            self._bundle = bundle
            self._version = version

        # Evaluate F4 (QWK + ±1 point agreement) on held-out test split
        te_preds = bundle.predict_batch(te_texts, batch_size=32)
        agreement = compute_agreement_report(te_y, te_preds, dims)
        baselines = compute_baseline_report(te_y, tr_y, dims)

        # Evaluate F3 (residual gaps controlling for human score + counterfactual surface-feature probe)
        te_profiles = [e["language_profile"] for e in te_e]
        fairness = audit_fairness_gaps(
            te_y,
            te_preds,
            te_profiles,
            dims,
            reference_profile="mtld_above_median",
            n_boot=2000,
            seed=self.settings.random_seed,
        )
        probe_texts = [apply_surface_feature_probe(t) for t in te_texts[:60]]
        probe_preds = bundle.predict_batch(probe_texts, batch_size=32)
        probe_delta = probe_preds - te_preds[: len(probe_texts)]
        fairness["counterfactual_surface_probe"] = {
            "n_pairs": len(probe_texts),
            "mean_delta_by_dimension": {
                d: round(float(np.mean(probe_delta[:, i])), 4)
                for i, d in enumerate(dims)
            },
            "overall_mean_delta": round(float(np.mean(probe_delta)), 4),
            "note": "Matched-content pairs with vs. without 4 regex surface substitutions "
            "(article/verb-agreement style edits). This is a surface-sensitivity probe, "
            "not a dialect or L2 simulation.",
        }

        # Evaluate F2 (adversarial length & rare-vocab inflation controls)
        adversarial = evaluate_adversarial_controls(
            bundle, te_e[:60], tolerance=tolerance
        )

        # Persist sample test model_scores & adversarial_checks into DB
        session.execute(delete(ModelScore).where(ModelScore.model_version == version))
        session.execute(
            delete(AdversarialCheck).where(AdversarialCheck.model_version == version)
        )
        now = _utcnow()
        for idx, e in enumerate(te_e[:40]):
            for d_i, dim in enumerate(dims):
                session.add(
                    ModelScore(
                        essay_id=e["id"],
                        model_version=version,
                        dimension=dim,
                        score=round(float(te_preds[idx, d_i]), 3),
                        evidence_json={"source": "held_out_eval"},
                        created_at=now,
                    )
                )
        for chk in adversarial["sample_checks"]:
            session.add(AdversarialCheck(model_version=version, created_at=now, **chk))

        plots = render_all_plots(agreement, fairness, adversarial, self.artifacts_dir)
        run_id = f"eval-{uuid.uuid4().hex[:10]}"
        full_report = {
            "run_id": run_id,
            "model_version": version,
            "backbone": self.settings.hf_model_name,
            "train_count": len(tr_e),
            "val_count": len(va_e),
            "test_count": len(te_e),
            "training_history": history,
            "agreement": agreement,
            "baselines": baselines,
            "model_beats_train_mean_within_1": bool(
                agreement["macro_within_1_point"]
                > baselines["train_mean"]["agreement"]["macro_within_1_point"]
            ),
            "model_beats_scale_midpoint_within_1": bool(
                agreement["macro_within_1_point"]
                > baselines["scale_midpoint"]["agreement"]["macro_within_1_point"]
            ),
            "fairness": fairness,
            "adversarial": {
                k: v for k, v in adversarial.items() if k != "sample_checks"
            },
            "artifacts": plots,
            "high_stakes_warning": "NOT FOR HIGH-STAKES DECISIONS WITHOUT HUMAN TEACHER REVIEW.",
        }
        (self.artifacts_dir / "eval_report.json").write_text(
            json.dumps(full_report, indent=2), encoding="utf-8"
        )
        session.add(
            EvaluationReport(
                run_id=run_id,
                model_version=version,
                agreement_json=agreement,
                fairness_json=fairness,
                adversarial_json=full_report["adversarial"],
                created_at=now,
            )
        )
        session.commit()
        return full_report

    def create_essay(
        self,
        session: Session,
        text: str,
        prompt_id: str = "ad_hoc",
        language_profile: str = "unlabelled",
    ) -> dict[str, Any]:
        """Persist a new essay (idempotent on text hash) without scoring. Backs POST /api/v1/essays."""
        wc = self.validate_essay_text(text)
        t_hash = sha256_text(text)
        existing = session.scalar(select(Essay).where(Essay.text_hash == t_hash))
        if existing:
            return {
                "id": existing.id,
                "prompt_id": existing.prompt_id,
                "text_hash": existing.text_hash[:16],
                "language_profile": existing.language_profile,
                "word_count": existing.word_count,
                "split": existing.split,
                "created": False,
            }
        essay = Essay(
            id=f"ESS-{t_hash[:10].upper()}",
            prompt_id=prompt_id,
            text_hash=t_hash,
            language_profile=language_profile,
            text_excerpt=text.strip()[:500],
            full_text=text.strip(),
            word_count=wc,
            split="inference",
        )
        session.add(essay)
        session.commit()
        return {
            "id": essay.id,
            "prompt_id": essay.prompt_id,
            "text_hash": essay.text_hash[:16],
            "language_profile": essay.language_profile,
            "word_count": essay.word_count,
            "split": essay.split,
            "created": True,
        }

    def score_essay(
        self,
        session: Session,
        text: str,
        prompt_id: str = "ad_hoc",
        language_profile: str = "unlabelled",
        persist: bool = True,
    ) -> dict[str, Any]:
        wc = self.validate_essay_text(text)
        version, bundle = self.ensure_loaded(session)
        scores, evidence, evidence_coverage = bundle.score_with_evidence(text)
        t_hash = sha256_text(text)
        essay_id = f"ADHOC-{t_hash[:10].upper()}"
        if persist:
            existing = session.scalar(select(Essay).where(Essay.text_hash == t_hash))
            if existing:
                essay_id = existing.id
            else:
                session.add(
                    Essay(
                        id=essay_id,
                        prompt_id=prompt_id,
                        text_hash=t_hash,
                        language_profile=language_profile,
                        text_excerpt=text.strip()[:500],
                        full_text=text.strip(),
                        word_count=wc,
                        split="inference",
                    )
                )
                session.flush()
            for dim, val in scores.items():
                session.add(
                    ModelScore(
                        essay_id=essay_id,
                        model_version=version,
                        dimension=dim,
                        score=val,
                        evidence_json={"top_sentences": evidence.get(dim, [])},
                    )
                )
            session.commit()
        return {
            "essay_id": essay_id,
            "text_hash": t_hash,
            "word_count": wc,
            "model_version": version,
            "scores": scores,
            "evidence": evidence,
            "evidence_coverage": evidence_coverage,
            "high_stakes_warning": "Formative aid only — never use for high-stakes grading without teacher review.",
        }
