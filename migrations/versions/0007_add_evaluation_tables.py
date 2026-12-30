"""add evaluation tables

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-31 00:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: Union[str, Sequence[str], None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    Create four tables for the quality and safety evaluation of Phase 16.

    - drift_scores: the answers and similarity scores of Phase 8, one row per prompt and engine.
    - eval_results: one row per run, or one row that says why something was not run.
    - eval_items:   the single questions behind a row of eval_results.
    - eval_jobs:    evaluations that somebody asked for, and how far they are.

    Every result points to run_manifests with its run_id, so the database refuses a result without
    a manifest. The CHECK rules make half-filled rows impossible.

    To store one more number of a run: add it to "metrics" in eval_scoring.py. That column holds
    JSON, so no migration is needed. To store one more column: write a new migration, and change
    eval_store.py or eval_jobs.py.
    """
    op.create_table(
        "drift_scores",
        sa.Column("run_id", sa.Text(), sa.ForeignKey("run_manifests.run_id"), primary_key=True),
        sa.Column("prompt_id", sa.Text(), primary_key=True),
        sa.Column("engine", sa.Text(), nullable=False),
        sa.Column("quantization", sa.Text(), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("reference_output", sa.Text(), nullable=False),
        sa.Column("candidate_output", sa.Text(), nullable=False),
        sa.Column("cosine_similarity", sa.Double(), nullable=False),
        # Filled if the score must not be used, with the reason. NULL means it is valid.
        sa.Column("excluded_reason", sa.Text()),
        sa.Column("measured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_sha256", sa.CHAR(64), nullable=False),
        sa.Column("reference_sha256", sa.CHAR(64), nullable=False),
    )
    op.create_table(
        "eval_results",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("suite", sa.Text(), nullable=False),
        sa.Column("configuration", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text()),
        sa.Column("run_id", sa.Text(), sa.ForeignKey("run_manifests.run_id"), unique=True),
        sa.Column("engine", sa.Text()),
        sa.Column("quantization", sa.Text()),
        sa.Column("evaluation_version", sa.Text(), nullable=False),
        sa.Column("measured_at", sa.DateTime(timezone=True)),
        sa.Column("metrics", postgresql.JSONB()),
        sa.CheckConstraint("status IN ('finished', 'not_run')", name="ck_eval_results_status"),
        sa.CheckConstraint(
            "status <> 'finished' OR (run_id IS NOT NULL AND metrics IS NOT NULL AND reason IS NULL)",
            name="ck_eval_results_finished_has_run",
        ),
        sa.CheckConstraint(
            "status <> 'not_run' OR (reason IS NOT NULL AND run_id IS NULL AND metrics IS NULL)",
            name="ck_eval_results_not_run_has_reason",
        ),
    )
    # At most one "not run" row per suite and engine, so storing twice does not repeat it.
    op.create_index(
        "uq_eval_results_not_run", "eval_results", ["suite", "configuration"], unique=True,
        postgresql_where=sa.text("status = 'not_run'"),
    )
    op.create_table(
        "eval_items",
        sa.Column("run_id", sa.Text(), sa.ForeignKey("eval_results.run_id"), primary_key=True),
        sa.Column("item_id", sa.Text(), primary_key=True),
        # NULL if the item is neither right nor wrong, as for the perplexity.
        sa.Column("correct", sa.Boolean()),
        sa.Column("details", postgresql.JSONB(), nullable=False),
    )
    op.create_table(
        "eval_jobs",
        sa.Column("job_id", sa.Text(), primary_key=True),
        sa.Column("suite", sa.Text(), nullable=False),
        sa.Column("configuration", sa.Text()),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("last_message", sa.Text()),
        sa.Column("error", sa.Text()),
        sa.Column(
            "run_ids", postgresql.ARRAY(sa.Text()), nullable=False, server_default=sa.text("'{}'::text[]")
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'finished', 'failed')", name="ck_eval_jobs_status"
        ),
    )


def downgrade() -> None:
    """Drop the tables. The files in eval_results/ and the Phase 8 files still hold every result."""
    op.drop_table("eval_jobs")
    op.drop_table("eval_items")
    op.drop_index("uq_eval_results_not_run", table_name="eval_results")
    op.drop_table("eval_results")
    op.drop_table("drift_scores")
