"""Keep the task owner and the private contact account separately."""

import sqlalchemy as sa
from alembic import op

revision = "32bf7a51cdc3"
down_revision = "491de30b85a1"
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_taskdelivery"


def change_inbox(batch, account):
    batch.drop_index("ix_task_delivery_inbox")
    batch.drop_constraint("uq_task_delivery_reply_event", type_="unique")
    batch.create_index("ix_task_delivery_inbox", [account, "recipient", "reply_state"])
    batch.create_unique_constraint("uq_task_delivery_reply_event", [account, "recipient", "reply_event"])


def upgrade(name: str = ""):
    if name:
        return
    op.add_column(TABLE, sa.Column("sender_bot_id", sa.String(255), nullable=True))
    op.execute(f"UPDATE {TABLE} SET sender_bot_id=bot_id")
    with op.batch_alter_table(TABLE) as batch:
        batch.alter_column("sender_bot_id", nullable=False, existing_type=sa.String(255))
        change_inbox(batch, "sender_bot_id")


def downgrade(name: str = ""):
    if name:
        return
    collision = (
        op.get_bind()
        .execute(
            sa.text(f"""SELECT 1 FROM {TABLE} WHERE reply_event IS NOT NULL
        GROUP BY bot_id, recipient, reply_event HAVING COUNT(*) > 1 LIMIT 1""")
        )
        .first()
    )
    if collision:
        raise RuntimeError("不同私聊账号的回执在旧版会发生冲突，无法无损降级。")
    with op.batch_alter_table(TABLE) as batch:
        change_inbox(batch, "bot_id")
        batch.drop_column("sender_bot_id")
