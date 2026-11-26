from datetime import datetime

import pytest
from sqlalchemy import Table, MetaData, text, select, inspect, create_engine
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext


@pytest.mark.parametrize("foreign_keys", [False, True])
def test_existing_group_and_private_receipts_survive_upgrade_and_downgrade(foreign_keys):
    from nonebot_plugin_ai_groupmate.migrations import (
        a8b9c0d1e2f3_add_brain_tasks as brain,
        e139b2c460af_add_task_delivery as old_delivery,
        f19a2d0ce941_share_task_action_receipts as shared,
    )

    engine = create_engine("sqlite://")
    now = datetime.now()
    with engine.begin() as db, Operations.context(MigrationContext.configure(db)):
        if foreign_keys:
            db.exec_driver_sql("PRAGMA foreign_keys=ON")
        brain.upgrade()
        old_delivery.upgrade()
        metadata = MetaData()
        tasks = Table(shared.TASK, metadata, autoload_with=db)
        actions = Table(shared.ACTION, metadata, autoload_with=db)
        contacts = Table(shared.DELIVERY, metadata, autoload_with=db)
        db.execute(
            tasks.insert().values(
                task_id="g",
                brain_id="b",
                bot_id="b",
                platform="qq",
                source_scene="s",
                source_message="m",
                source_user="u",
                request="原委托",
                status="completed",
                revision=1,
                deadline=now,
                created_at=now,
                updated_at=now,
            )
        )
        db.execute(
            actions.insert().values(
                action_id="group",
                task_id="g",
                logical_step="ask",
                effect_slot="message",
                platform="qq",
                target_scene="group",
                content="何时出发",
                status="confirmed",
                receipt_message_id="original",
                created_at=now,
                updated_at=now,
            )
        )
        for state in ("unknown", "sent", "rejected"):
            db.execute(
                contacts.insert().values(
                    id=state,
                    operation_key=state,
                    bot_id="b",
                    origin="s",
                    private_origin=False,
                    task_name="活动",
                    recipient="u",
                    topic="集合",
                    state=state,
                    message_id="dm" if state == "sent" else None,
                    reply_state="waiting",
                    created_at=now,
                )
            )
        shared.upgrade()
        assert db.execute(text(f"SELECT submission_key FROM {shared.TASK}")).scalar_one() == "m"
        assert dict(db.execute(select(actions.c.action_id, actions.c.status)).tuples().all()) == {
            "group": "confirmed",
            "sent": "confirmed",
            "unknown": "delivery_unknown",
            "rejected": "rejected",
        }
        assert {fk["name"] for fk in inspect(db).get_foreign_keys(shared.DELIVERY)} == {
            "fk_task_delivery_action",
            "fk_task_reply_action",
        }
        assert db.execute(text("PRAGMA foreign_key_check")).all() == []
        shared.downgrade()
        assert db.execute(select(actions.c.action_id)).scalars().all() == ["group"]
        assert dict(db.execute(select(contacts.c.id, contacts.c.state)).tuples().all()) == {
            state: state for state in ("unknown", "sent", "rejected")
        }
        assert db.execute(select(contacts.c.message_id).where(contacts.c.id == "sent")).scalar_one() == "dm"
