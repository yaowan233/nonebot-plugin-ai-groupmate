"""Keep a bounded record of earlier steps on an existing initiative."""

import sqlalchemy as sa
from alembic import op

revision = "9c32a54bcf71"
down_revision = "4eab83d17c95"
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_initiative"


def upgrade(name: str = "") -> None:
    if not name:
        op.add_column(TABLE, sa.Column("progress", sa.JSON(), nullable=True))


def downgrade(name: str = "") -> None:
    if not name:
        with op.batch_alter_table(TABLE) as table:
            table.drop_column("progress")
