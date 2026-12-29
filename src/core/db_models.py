"""ORM models matching Brief Section 6 exact names: essays, human_scores, model_scores."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.core.db import Base

JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Essay(Base):
    """Brief Table 1: essays(id, prompt_id, text_hash, language_profile)."""

    __tablename__ = "essays"
    __table_args__ = (
        Index("idx_essays_profile", "language_profile"),
        Index("idx_essays_split", "split"),
    )

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    prompt_id: Mapped[str] = mapped_column(String(40), nullable=False)
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    language_profile: Mapped[str] = mapped_column(String(32), nullable=False)
    text_excerpt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    word_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    split: Mapped[str] = mapped_column(String(12), nullable=False, default="test")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class HumanScore(Base):
    """Brief Table 2: human_scores(essay_id, grader_id, dimension, score)."""

    __tablename__ = "human_scores"
    __table_args__ = (Index("idx_human_scores_essay_dim", "essay_id", "dimension"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    essay_id: Mapped[str] = mapped_column(ForeignKey("essays.id", ondelete="CASCADE"), nullable=False)
    grader_id: Mapped[str] = mapped_column(String(40), nullable=False)
    dimension: Mapped[str] = mapped_column(String(32), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class ModelScore(Base):
    """Brief Table 3: model_scores(essay_id, model_version, dimension, score, evidence_json)."""

    __tablename__ = "model_scores"
    __table_args__ = (Index("idx_model_scores_essay_ver", "essay_id", "model_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    essay_id: Mapped[str] = mapped_column(ForeignKey("essays.id", ondelete="CASCADE"), nullable=False)
    model_version: Mapped[str] = mapped_column(String(48), nullable=False)
    dimension: Mapped[str] = mapped_column(String(32), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class AdversarialCheck(Base):
    __tablename__ = "adversarial_checks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    essay_id: Mapped[str] = mapped_column(ForeignKey("essays.id", ondelete="CASCADE"), nullable=False)
    model_version: Mapped[str] = mapped_column(String(48), nullable=False)
    perturbation_type: Mapped[str] = mapped_column(String(40), nullable=False)
    dimension: Mapped[str] = mapped_column(String(32), nullable=False)
    base_score: Mapped[float] = mapped_column(Float, nullable=False)
    perturbed_score: Mapped[float] = mapped_column(Float, nullable=False)
    delta: Mapped[float] = mapped_column(Float, nullable=False)
    within_tolerance: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class EvaluationReport(Base):
    __tablename__ = "evaluation_reports"

    run_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    model_version: Mapped[str] = mapped_column(String(48), nullable=False)
    agreement_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False, default=dict)
    fairness_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False, default=dict)
    adversarial_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
