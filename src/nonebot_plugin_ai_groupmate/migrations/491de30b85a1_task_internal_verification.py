"""Separate private settlement inputs from permission to publish their values."""

import sqlalchemy as sa
from alembic import op

from nonebot_plugin_ai_groupmate.task_disclosure import declaration, labeled_items

revision = "491de30b85a1"
down_revision = "f2b071dca945"
branch_labels = None
depends_on = None

PREFIX = "nonebot_plugin_ai_groupmate_"
TABLE = PREFIX + "taskprivateitem"


def upgrade(name: str = "") -> None:
    if name:
        return
    op.add_column(TABLE, sa.Column("verify_at_end", sa.Boolean(), nullable=False, server_default=sa.false()))
    items = sa.table(
        TABLE, sa.column("id"), sa.column("reveal_at_end", sa.Boolean), sa.column("verify_at_end", sa.Boolean)
    )
    db = op.get_bind()
    db.execute(items.update().where(items.c.reveal_at_end.is_(True)).values(verify_at_end=True))
    # Older records did not distinguish private calculation inputs from delivery-only secrets.
    # Recover positively identified inputs from their own task's confirmed private deliveries.
    rows = db.execute(
        sa.text(f"""SELECT d.bot_id, d.origin, d.private_origin, d.task_name, d.recipient, a.content
        FROM {PREFIX}taskdelivery d JOIN {PREFIX}brainaction a ON a.action_id=d.id
        WHERE d.destination_kind='private' AND d.task_name<>'' AND a.status='confirmed'""")
    )
    for bot, origin, private, task, recipient, content in rows:
        ids = [
            declaration(bot, origin, bool(private), task, item)["id"]
            for item in labeled_items(recipient, content)
            if item.verification_allowed
        ]
        if ids:
            db.execute(items.update().where(items.c.id.in_(ids)).values(verify_at_end=True))


def downgrade(name: str = "") -> None:
    if not name:
        op.drop_column(TABLE, "verify_at_end")
