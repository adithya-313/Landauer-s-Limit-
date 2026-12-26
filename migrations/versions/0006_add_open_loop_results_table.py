"""add open_loop_results table

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-27 01:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0006"
down_revision: Union[str, Sequence[str], None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    Create the table for the open-loop benchmark: one row per run, so three rows per point.

    run_id points to run_manifests, which says how the run was made. The database refuses a result
    without a manifest. Latency can be NULL if every request of a run failed, and power and energy
    can be NULL if they were not measured. NULL means "unknown" and never "zero".

    To store one more number: add a new migration, and add the column to RESULT_COLUMNS in
    open_loop_store.py.
    """
    op.create_table(
        "open_loop_results",
        sa.Column("run_id", sa.Text(), sa.ForeignKey("run_manifests.run_id"), primary_key=True),
        sa.Column("scenario", sa.Text(), nullable=False),
        sa.Column("configuration", sa.Text(), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("request_rate", sa.Double(), nullable=False),
        sa.Column("repetition", sa.Integer(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("slo_version", sa.Text(), nullable=False),
        sa.Column("requests", sa.Integer(), nullable=False),
        sa.Column("failed", sa.Integer(), nullable=False),
        sa.Column("duration_s", sa.Double(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("request_throughput", sa.Double(), nullable=False),
        sa.Column("output_token_throughput", sa.Double(), nullable=False),
        sa.Column("goodput_premium", sa.Double(), nullable=False),
        sa.Column("goodput_free", sa.Double(), nullable=False),
        sa.Column("ttft_p50_ms", sa.Double()),
        sa.Column("ttft_p95_ms", sa.Double()),
        sa.Column("itl_p50_ms", sa.Double()),
        sa.Column("itl_p95_ms", sa.Double()),
        sa.Column("total_p50_ms", sa.Double()),
        sa.Column("total_p95_ms", sa.Double()),
        sa.Column("mean_power_w", sa.Double()),
        sa.Column("joules_per_1k_tokens", sa.Double()),
        sa.CheckConstraint("path IN ('direct', 'gateway')", name="ck_open_loop_results_path"),
    )


def downgrade() -> None:
    """Drop the table. The files in bench_results/ still hold every result."""
    op.drop_table("open_loop_results")
