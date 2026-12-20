"""Keep scoped source references and the outcome of the private response review."""

import sqlalchemy as sa
from alembic import op

revision = "93f27e1764bb"
down_revision = "c9c805b6e1d4"
branch_labels = None
depends_on = None

NOTE = "nonebot_plugin_ai_groupmate_initiative"
POST = "nonebot_plugin_ai_groupmate_initiativepost"


def upgrade(name: str = "") -> None:
    if not name:
        op.add_column(NOTE, sa.Column("inspiration", sa.JSON(none_as_null=True), nullable=True))
        op.add_column(POST, sa.Column("reaction", sa.String(16), nullable=True))


def downgrade(name: str = "") -> None:
    if not name:
        with op.batch_alter_table(POST) as table:
            table.drop_column("reaction")
        with op.batch_alter_table(NOTE) as table:
            table.drop_column("inspiration")
