"""Persist the allocation plan and ledger with the originating task version."""

import sqlalchemy as sa
from alembic import op

revision = "d1c62a93ab74"
down_revision = "32bf7a51cdc3"
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_agenttaskrecord"


def upgrade(name: str = ""):
    if not name:
        op.add_column(TABLE, sa.Column("round_state", sa.JSON(none_as_null=True), nullable=True))


def downgrade(name: str = ""):
    if not name:
        if op.get_bind().execute(sa.text(f"SELECT 1 FROM {TABLE} WHERE round_state IS NOT NULL LIMIT 1")).first():
            raise RuntimeError("现有轮次包含分配记录和账本，无法无损降级。")
        op.drop_column(TABLE, "round_state")
