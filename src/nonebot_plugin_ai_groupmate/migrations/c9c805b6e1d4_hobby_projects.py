"""Keep private work and an independent follow-up for confirmed invitations."""

import sqlalchemy as sa
from alembic import op

revision = "c9c805b6e1d4"
down_revision = "a81b306952c4"
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_initiative"


def upgrade(name: str = "") -> None:
    if name:
        return
    op.add_column(TABLE, sa.Column("theme", sa.String(40), nullable=True))
    op.add_column(TABLE, sa.Column("first_attempt_at", sa.DateTime(), nullable=True))
    op.add_column(TABLE, sa.Column("project", sa.JSON(none_as_null=True), nullable=True))
    op.add_column(TABLE, sa.Column("feedback_at", sa.DateTime(), nullable=True))
    op.create_index("ix_initiative_feedback", TABLE, ["feedback_at"])


def downgrade(name: str = "") -> None:
    if name:
        return
    op.drop_index("ix_initiative_feedback", table_name=TABLE)
    with op.batch_alter_table(TABLE) as table:
        table.drop_column("feedback_at")
        table.drop_column("project")
        table.drop_column("first_attempt_at")
        table.drop_column("theme")
