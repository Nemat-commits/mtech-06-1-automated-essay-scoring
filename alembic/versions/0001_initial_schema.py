"""Initial schema for Project 06.1."""
from __future__ import annotations
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None
JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "essays",
        sa.Column("id", sa.String(40), primary_key=True),
        sa.Column("prompt_id", sa.String(40), nullable=False),
        sa.Column("text_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("language_profile", sa.String(32), nullable=False),
        sa.Column("text_excerpt", sa.Text(), nullable=False),
        sa.Column("full_text", sa.Text(), nullable=False),
        sa.Column("word_count", sa.Integer(), nullable=False),
        sa.Column("split", sa.String(12), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("split IN ('train', 'val', 'test', 'inference')", name="ck_essays_split_allowed"),
        sa.CheckConstraint("word_count >= 0", name="ck_essays_word_count_nonnegative"),
    )
    op.create_index("idx_essays_profile", "essays", ["language_profile"])
    op.create_index("idx_essays_split", "essays", ["split"])

    op.create_table(
        "human_scores",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("essay_id", sa.String(40), sa.ForeignKey("essays.id", ondelete="CASCADE"), nullable=False),
        sa.Column("grader_id", sa.String(40), nullable=False),
        sa.Column("dimension", sa.String(32), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("score >= 1.0 AND score <= 5.0", name="ck_human_scores_score_range"),
    )
    op.create_index("idx_human_scores_essay_dim", "human_scores", ["essay_id", "dimension"])

    op.create_table(
        "model_scores",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("essay_id", sa.String(40), sa.ForeignKey("essays.id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_version", sa.String(48), nullable=False),
        sa.Column("dimension", sa.String(32), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("evidence_json", JSON_TYPE, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("score >= 1.0 AND score <= 5.0", name="ck_model_scores_score_range"),
    )
    op.create_index("idx_model_scores_essay_ver", "model_scores", ["essay_id", "model_version"])

    op.create_table(
        "adversarial_checks",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("essay_id", sa.String(40), sa.ForeignKey("essays.id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_version", sa.String(48), nullable=False),
        sa.Column("perturbation_type", sa.String(40), nullable=False),
        sa.Column("dimension", sa.String(32), nullable=False),
        sa.Column("base_score", sa.Float(), nullable=False),
        sa.Column("perturbed_score", sa.Float(), nullable=False),
        sa.Column("delta", sa.Float(), nullable=False),
        sa.Column("within_tolerance", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "evaluation_reports",
        sa.Column("run_id", sa.String(40), primary_key=True),
        sa.Column("model_version", sa.String(48), nullable=False),
        sa.Column("agreement_json", JSON_TYPE, nullable=False),
        sa.Column("fairness_json", JSON_TYPE, nullable=False),
        sa.Column("adversarial_json", JSON_TYPE, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("evaluation_reports")
    op.drop_table("adversarial_checks")
    op.drop_table("model_scores")
    op.drop_table("human_scores")
    op.drop_table("essays")
