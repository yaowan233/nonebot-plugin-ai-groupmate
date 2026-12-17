"""Track bounded, account-specific OneBot friend invitations."""

import sqlalchemy as sa
from alembic import op

revision = "bf02ab10ec64"
down_revision = "601cd5bf7d13"
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_friendinvitation"


def upgrade(name: str = "") -> None:
    if name:
        return
    op.create_table(
        TABLE,
        sa.Column("sender_id", sa.String(255), primary_key=True),
        sa.Column("recipient", sa.String(255), primary_key=True),
        sa.Column("token", sa.String(32), nullable=False),
        sa.Column("host_id", sa.String(255), nullable=False),
        sa.Column("group_id", sa.String(255), nullable=False),
        sa.Column("origin", sa.String(255), nullable=False),
        sa.Column("private", sa.Boolean(), nullable=False),
        sa.Column("requester", sa.String(255), nullable=False),
        sa.Column("task_name", sa.String(80), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_friend_invitation_status", TABLE, ["status", "expires_at"])


def downgrade(name: str = "") -> None:
    if not name:
        op.drop_table(TABLE)
