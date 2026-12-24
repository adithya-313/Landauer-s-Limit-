"""add tenant limit columns

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-25 00:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: Union[str, Sequence[str], None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    Let tenants stored in Postgres have the same optional settings as tenants.yaml.

    Adds tokens_per_minute, spend_cap_per_day and cache_mode to the tenants table. All three
    can be NULL, so existing rows stay valid. NULL means "not set": the gateway then applies
    no limit, or the default cache mode "isolated" (see load_tenants_from_pg in tenants.py).

    The CHECK constraints repeat the rules of the Tenant model, so a bad value is refused when
    it is written instead of stopping the gateway the next time it starts. A CHECK passes when
    its column is NULL, so no separate NULL case is needed.
    """
    op.add_column("tenants", sa.Column("tokens_per_minute", sa.Integer(), nullable=True))
    op.add_column("tenants", sa.Column("spend_cap_per_day", postgresql.DOUBLE_PRECISION(), nullable=True))
    op.add_column("tenants", sa.Column("cache_mode", sa.Text(), nullable=True))

    op.create_check_constraint(
        "tenants_tokens_per_minute_check",
        "tenants",
        "tokens_per_minute > 0",
    )
    # Postgres sorts NaN above every number, so "> 0" alone would accept it. The upper bound
    # refuses both NaN and Infinity, which would be caps that no spending can ever reach.
    op.create_check_constraint(
        "tenants_spend_cap_per_day_check",
        "tenants",
        "spend_cap_per_day > 0 AND spend_cap_per_day < 'Infinity'::double precision",
    )
    op.create_check_constraint(
        "tenants_cache_mode_check",
        "tenants",
        "cache_mode IN ('isolated', 'shared', 'off')",
    )


def downgrade() -> None:
    """Remove the three columns. Any limits stored in them are lost."""
    op.drop_constraint("tenants_cache_mode_check", "tenants", type_="check")
    op.drop_constraint("tenants_spend_cap_per_day_check", "tenants", type_="check")
    op.drop_constraint("tenants_tokens_per_minute_check", "tenants", type_="check")
    op.drop_column("tenants", "cache_mode")
    op.drop_column("tenants", "spend_cap_per_day")
    op.drop_column("tenants", "tokens_per_minute")
