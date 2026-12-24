"""add trace_id to telemetry_events

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-25 03:40:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: Union[str, Sequence[str], None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    Link every telemetry row to its trace in Jaeger.

    The column can be NULL, so existing rows stay valid. NULL means there is no trace: the row
    is older than this column, tracing was off, or the request was not picked for recording.
    """
    op.add_column("telemetry_events", sa.Column("trace_id", sa.Text(), nullable=True))


def downgrade() -> None:
    """Remove the column. The links are lost, but the traces themselves are not touched."""
    op.drop_column("telemetry_events", "trace_id")
