"""Remember self-directed interests, local views and shared experiences."""

import sqlalchemy as sa
from alembic import op

revision = "601cd5bf7d13"
down_revision = "e91bf74c023a"
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_initiative"


def upgrade(name: str = "") -> None:
    if name:
        return
    op.create_table(
        TABLE,
        sa.Column("bot_id", sa.String(255), primary_key=True),
        sa.Column("session_id", sa.String(255), primary_key=True),
        sa.Column("title", sa.String(40), primary_key=True),
        sa.Column("revision", sa.String(32), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("thought", sa.Text(), nullable=False),
        sa.Column("sources", sa.JSON(), nullable=False),
        sa.Column("signals", sa.JSON(), nullable=False),
        sa.Column("peer", sa.String(255)),
        sa.Column("wake_at", sa.DateTime()),
        sa.Column("wake_reason", sa.String(32), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_initiative_due", TABLE, ["wake_at"])
    op.create_index("ix_initiative_expiry", TABLE, ["expires_at"])


def downgrade(name: str = "") -> None:
    if not name:
        op.drop_table(TABLE)
