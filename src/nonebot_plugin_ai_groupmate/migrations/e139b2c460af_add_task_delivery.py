"""Track task contact attempts and replies independently of chat history."""

import sqlalchemy as sa
from alembic import op

revision = "e139b2c460af"
down_revision = "d62e1a9f730b"
branch_labels = None
depends_on = None
TABLE = "nonebot_plugin_ai_groupmate_taskdelivery"


def upgrade(name: str = "") -> None:
    if name:
        return
    op.create_table(
        TABLE,
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("operation_key", sa.String(64), nullable=False, unique=True),
        sa.Column("bot_id", sa.String(255), nullable=False),
        sa.Column("origin", sa.String(255), nullable=False),
        sa.Column("private_origin", sa.Boolean(), nullable=False),
        sa.Column("task_name", sa.String(80), nullable=False),
        sa.Column("recipient", sa.String(255), nullable=False),
        sa.Column("topic", sa.String(80), nullable=False),
        sa.Column("state", sa.String(12), nullable=False),
        sa.Column("message_id", sa.String(255)),
        sa.Column("reply_state", sa.String(12), nullable=False),
        sa.Column("reply_event", sa.String(255)),
        sa.Column("feedback", sa.Text()),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("bot_id", "recipient", "reply_event", name="uq_task_delivery_reply_event"),
        info={"bind_key": "nonebot_plugin_ai_groupmate"},
    )
    op.create_index("ix_task_delivery_inbox", TABLE, ["bot_id", "recipient", "reply_state"])
    op.create_index("ix_task_delivery_origin", TABLE, ["bot_id", "origin", "private_origin", "task_name"])


def downgrade(name: str = "") -> None:
    if not name:
        op.drop_table(TABLE)
