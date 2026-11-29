import aiosqlite
import pytest

from snug.storage.db import load_migrations, migrate, open_db, schema_version


@pytest.fixture
async def db(tmp_path):
    connection = await open_db(tmp_path / "test.db")
    yield connection
    await connection.close()


async def table_names(db):
    async with db.execute("SELECT name FROM sqlite_master WHERE type = 'table'") as cursor:
        return {row["name"] async for row in cursor}


async def test_migrate_creates_schema_and_sets_version(db):
    version = await migrate(db)
    assert version == len(load_migrations())
    assert await schema_version(db) == version
    assert {"jobs", "request_log"} <= await table_names(db)


async def test_migrate_twice_is_a_no_op(db):
    first = await migrate(db)
    assert await migrate(db) == first


async def test_failed_migration_rolls_back_completely(db):
    migrations = [
        (1, "CREATE TABLE ok (id INTEGER);"),
        (2, "CREATE TABLE half (id INTEGER); INSERT INTO missing VALUES (1);"),
    ]
    with pytest.raises(aiosqlite.OperationalError):
        await migrate(db, migrations)
    assert await schema_version(db) == 1
    tables = await table_names(db)
    assert "ok" in tables
    assert "half" not in tables


async def test_job_state_is_constrained(db):
    await migrate(db)
    with pytest.raises(aiosqlite.IntegrityError):
        await db.execute(
            "INSERT INTO jobs (id, created_at, updated_at, endpoint, model, request, state,"
            " purpose) VALUES ('j', 't', 't', 'e', 'm', '{}', 'nonsense', 'test')"
        )


async def test_wal_and_foreign_keys_are_on(db):
    async with db.execute("PRAGMA journal_mode") as cursor:
        assert (await cursor.fetchone())[0] == "wal"
    async with db.execute("PRAGMA foreign_keys") as cursor:
        assert (await cursor.fetchone())[0] == 1
