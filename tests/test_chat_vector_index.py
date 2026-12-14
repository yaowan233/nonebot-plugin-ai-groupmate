import pytest
from sqlalchemy import inspect, create_engine
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext


@pytest.mark.parametrize("already_indexed", [False, True])
def test_chat_vector_index_migration_matches_model(already_indexed):
    from nonebot_plugin_ai_groupmate.model import ChatHistory
    from nonebot_plugin_ai_groupmate.migrations import e91bf74c023a_chat_vector_index as migration

    table = ChatHistory.__table__
    index = next(i for i in table.indexes if i.name == "ix_chat_session_type_vector_version")
    assert index.columns.keys() == ["session_id", "content_type", "vectorized_version"]

    engine = create_engine("sqlite://")
    with engine.begin() as db, Operations.context(MigrationContext.configure(db)):
        table.create(db)
        if not already_indexed:
            index.drop(db)
        migration.upgrade()
        indexes = {i["name"]: i for i in inspect(db).get_indexes(table.name)}
        assert indexes[index.name]["column_names"] == index.columns.keys()
        assert not indexes[index.name]["unique"]

        migration.downgrade()
        assert index.name not in {i["name"] for i in inspect(db).get_indexes(table.name)}
