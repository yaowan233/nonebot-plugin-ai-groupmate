"""Separate personal projects from possible group openings."""

import sqlalchemy as sa
from alembic import op

revision = "a81b306952c4"
down_revision = "9c32a54bcf71"
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_initiative"
POST = "nonebot_plugin_ai_groupmate_initiativepost"


def upgrade(name: str = "") -> None:
    if name:
        return
    op.add_column(TABLE, sa.Column("next_step", sa.Text(), nullable=True))
    op.add_column(TABLE, sa.Column("share", sa.Text(), nullable=True))
    op.add_column(TABLE, sa.Column("share_at", sa.DateTime(), nullable=True))
    op.add_column(TABLE, sa.Column("share_retry_at", sa.DateTime(), nullable=True))
    op.create_index("ix_initiative_share", TABLE, ["share_at"])
    op.create_table(
        POST,
        sa.Column("platform", sa.String(64), primary_key=True),
        sa.Column("bot_id", sa.String(255), primary_key=True),
        sa.Column("session_id", sa.String(255), primary_key=True),
        sa.Column("message_id", sa.String(255), primary_key=True),
        sa.Column("title", sa.String(40), nullable=False),
        sa.Column("excerpt", sa.Text(), nullable=False),
        sa.Column("opening", sa.Boolean(), nullable=False),
        sa.Column("continued_by", sa.String(255)),
        sa.Column("stopped", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_initiative_post_scope", POST, ["bot_id", "session_id", "platform", "created_at"])
    op.create_index("ix_initiative_post_expiry", POST, ["created_at"])


def downgrade(name: str = "") -> None:
    if name:
        return
    op.drop_table(POST)
    op.drop_index("ix_initiative_share", table_name=TABLE)
    with op.batch_alter_table(TABLE) as table:
        table.drop_column("share_retry_at")
        table.drop_column("share_at")
        table.drop_column("share")
        table.drop_column("next_step")
