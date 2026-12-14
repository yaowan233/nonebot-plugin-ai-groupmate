"""Keep the chat vectorization index in sync with the ORM."""

from alembic import op

revision = "e91bf74c023a"
down_revision = "d1c62a93ab74"
branch_labels = None
depends_on = None

TABLE = "nonebot_plugin_ai_groupmate_chathistory"
INDEX = "ix_chat_session_type_vector_version"


def upgrade(name: str = "") -> None:
    if name:
        return
    # Some installations already have this index on their chat history.
    op.create_index(
        INDEX,
        TABLE,
        ["session_id", "content_type", "vectorized_version"],
        if_not_exists=True,
    )


def downgrade(name: str = "") -> None:
    if not name:
        op.drop_index(INDEX, table_name=TABLE)
