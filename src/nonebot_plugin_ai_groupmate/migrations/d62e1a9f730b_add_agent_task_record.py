"""Persist private Agent task records and join the scheduling and memory branches."""

import sqlalchemy as sa
from alembic import op

revision = "d62e1a9f730b"
down_revision = ("c8f2a6d1e905", "b7e2a9c4d601")
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_agenttaskrecord"


def upgrade(name: str = "") -> None:
    if name:
        return
    op.create_table(
        TABLE,
        sa.Column("bot_id", sa.String(255), primary_key=True),
        sa.Column("session_id", sa.String(255), primary_key=True),
        sa.Column("is_private", sa.Boolean(), primary_key=True),
        sa.Column("name", sa.String(80), primary_key=True),
        sa.Column("notes", sa.Text(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("completed", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        info={"bind_key": "nonebot_plugin_ai_groupmate"},
    )
    op.create_index("ix_agent_task_record_list", TABLE, ["bot_id", "session_id", "is_private", "completed", "updated_at"])


def downgrade(name: str = "") -> None:
    if not name:
        op.drop_table(TABLE)
