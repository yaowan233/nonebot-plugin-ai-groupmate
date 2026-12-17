"""Durable decisions on account-scoped external events."""

import sqlalchemy as sa
from alembic import op

revision = "4eab83d17c95"
down_revision = "bf02ab10ec64"
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_agentevent"


def upgrade(name: str = "") -> None:
    if name:
        return
    op.create_table(
        TABLE,
        sa.Column("event_id", sa.String(64), primary_key=True),
        sa.Column("platform", sa.String(64), nullable=False),
        sa.Column("bot_id", sa.String(255), nullable=False),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("actor_id", sa.String(255), nullable=False),
        sa.Column("sealed_payload", sa.Text(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(), nullable=False),
        sa.Column("review_at", sa.DateTime()),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_agent_event_due", TABLE, ["status", "review_at"])
    op.create_index("ix_agent_event_expiry", TABLE, ["expires_at"])


def downgrade(name: str = "") -> None:
    if not name:
        op.drop_table(TABLE)
