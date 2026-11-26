"""Persist the audience and end-of-task release policy of private assignments."""

import sqlalchemy as sa
from alembic import op

from nonebot_plugin_ai_groupmate.task_disclosure import declaration, labeled_items

revision = "f2b071dca945"
down_revision = "f19a2d0ce941"
branch_labels = None
depends_on = None

P = "nonebot_plugin_ai_groupmate_"
TABLE = P + "taskprivateitem"


def upgrade(name: str = "") -> None:
    if name:
        return
    items = op.create_table(
        TABLE,
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("bot_id", sa.String(255), nullable=False),
        sa.Column("origin", sa.String(255), nullable=False),
        sa.Column("private_origin", sa.Boolean(), nullable=False),
        sa.Column("task_name", sa.String(80), nullable=False),
        sa.Column("recipient", sa.String(255), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.Column("literal", sa.Text(), nullable=False),
        sa.Column("reveal_at_end", sa.Boolean(), nullable=False),
        sa.Column("released", sa.Boolean(), nullable=False, server_default=sa.false()),
        info={"bind_key": "nonebot_plugin_ai_groupmate"},
    )
    op.create_index("ix_task_private_origin", TABLE, ["bot_id", "origin", "private_origin"])
    op.create_index("ix_task_private_recipient", TABLE, ["bot_id", "recipient"])
    db = op.get_bind()
    rows = db.execute(
        sa.text(f"""SELECT d.bot_id, d.origin, d.private_origin, d.task_name, d.recipient, a.content
        FROM {P}taskdelivery d JOIN {P}brainaction a ON a.action_id=d.id
        WHERE d.destination_kind='private' AND d.task_name<>''""")
    )
    for bot, origin, private, task, recipient, content in rows:
        for item in labeled_items(recipient, content):
            values = declaration(bot, origin, bool(private), task, item)
            if not db.execute(sa.select(items.c.id).where(items.c.id == values["id"])).first():
                db.execute(items.insert().values(**values))


def downgrade(name: str = "") -> None:
    if not name:
        op.drop_table(TABLE)
