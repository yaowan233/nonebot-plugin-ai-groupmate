"""Persist the last sharing opportunity and evidence of distinct replies."""

import sqlalchemy as sa
from alembic import op

revision = "d268b05b9a76"
down_revision = "93f27e1764bb"
branch_labels = None
depends_on = None

NOTE = "nonebot_plugin_ai_groupmate_initiative"
POST = "nonebot_plugin_ai_groupmate_initiativepost"


def upgrade(name: str = "") -> None:
    if not name:
        op.add_column(NOTE, sa.Column("share_review", sa.JSON(none_as_null=True), nullable=True))
        op.add_column(POST, sa.Column("engagement", sa.JSON(none_as_null=True), nullable=True))


def downgrade(name: str = "") -> None:
    if not name:
        with op.batch_alter_table(POST) as table:
            table.drop_column("engagement")
        with op.batch_alter_table(NOTE) as table:
            table.drop_column("share_review")
