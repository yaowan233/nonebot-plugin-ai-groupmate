"""Use the coordinator's action journal for Agent task deliveries."""

import sqlalchemy as sa
from alembic import op

revision = "f19a2d0ce941"
down_revision = ("b1e2a3c4d5f6", "d6b9a3e2c710", "e139b2c460af")
branch_labels = None
depends_on = None

PREFIX = "nonebot_plugin_ai_groupmate_"
TASK = PREFIX + "braintask"
ACTION = PREFIX + "brainaction"
DELIVERY = PREFIX + "taskdelivery"


def upgrade(name: str = "") -> None:
    if name:
        return
    # Keep the original unique key and its index. Renaming it in place avoids
    # rebuilding the parent of live waits, actions and candidate decisions on SQLite.
    op.alter_column(
        TASK, "source_message", new_column_name="submission_key", existing_type=sa.String(255), existing_nullable=False
    )
    op.add_column(TASK, sa.Column("source_message", sa.String(255), nullable=False, server_default=""))
    op.add_column(TASK, sa.Column("record_name", sa.String(80)))
    op.add_column(TASK, sa.Column("requested_target", sa.String(255)))
    op.execute(f"UPDATE {TASK} SET source_message = submission_key")
    with op.batch_alter_table(ACTION) as batch:
        batch.alter_column("task_id", existing_type=sa.String(32), nullable=True)

    # Preserve the IDs and operation keys previously exposed by read_task_record.
    op.execute(f"""INSERT INTO {ACTION}
        (action_id, logical_step, effect_slot, platform, target_scene, content, status,
         receipt_message_id, created_at, updated_at)
        SELECT id, 'private', 'message', 'unknown', recipient, '',
            CASE state WHEN 'sent' THEN 'confirmed' WHEN 'rejected' THEN 'rejected' ELSE 'delivery_unknown' END,
            message_id, created_at, created_at FROM {DELIVERY}""")
    with op.batch_alter_table(DELIVERY) as batch:
        batch.drop_column("state")
        batch.drop_column("message_id")
        batch.add_column(sa.Column("destination_kind", sa.String(12), nullable=False, server_default="private"))
        batch.add_column(sa.Column("relay_id", sa.String(32)))
        batch.create_foreign_key("fk_task_delivery_action", ACTION, ["id"], ["action_id"])
        batch.create_foreign_key("fk_task_reply_action", ACTION, ["relay_id"], ["action_id"])


def downgrade(name: str = "") -> None:
    if name:
        return
    duplicates = (
        op.get_bind()
        .execute(
            sa.text(f"""SELECT COUNT(*) FROM (
        SELECT source_message FROM {TASK} GROUP BY brain_id, platform, source_scene, source_message
        HAVING COUNT(*) > 1) AS duplicates""")
        )
        .scalar_one()
    )
    if duplicates:
        raise RuntimeError("旧版不支持同一来源消息的多项协调记录，无法无损降级。")
    with op.batch_alter_table(DELIVERY) as batch:
        batch.drop_constraint("fk_task_delivery_action", type_="foreignkey")
        batch.drop_constraint("fk_task_reply_action", type_="foreignkey")
        batch.add_column(sa.Column("state", sa.String(12), nullable=False, server_default="unknown"))
        batch.add_column(sa.Column("message_id", sa.String(255)))
    op.execute(f"""UPDATE {DELIVERY} SET state = (SELECT CASE status WHEN 'confirmed' THEN 'sent'
        WHEN 'rejected' THEN 'rejected' ELSE 'unknown' END FROM {ACTION} WHERE action_id = {DELIVERY}.id),
        message_id = (SELECT receipt_message_id FROM {ACTION} WHERE action_id = {DELIVERY}.id)""")
    op.execute(f"DELETE FROM {DELIVERY} WHERE destination_kind = 'group'")
    with op.batch_alter_table(DELIVERY) as batch:
        batch.drop_column("destination_kind")
        batch.drop_column("relay_id")
    op.execute(f"DELETE FROM {ACTION} WHERE task_id IS NULL")
    with op.batch_alter_table(ACTION) as batch:
        batch.alter_column("task_id", existing_type=sa.String(32), nullable=False)
    op.execute(f"UPDATE {TASK} SET submission_key = source_message")
    for column in ("source_message", "record_name", "requested_target"):
        op.drop_column(TASK, column)
    op.alter_column(
        TASK, "submission_key", new_column_name="source_message", existing_type=sa.String(255), existing_nullable=False
    )
