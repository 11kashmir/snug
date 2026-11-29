"""SQLite connection and migrations.

The schema version lives in SQLite's own ``PRAGMA user_version``. Migrations are
numbered SQL scripts (``0001_name.sql``) applied in order, each in a transaction
together with its version bump, so a failed script leaves the database untouched.
"""

import re
from importlib import resources
from pathlib import Path

import aiosqlite

Migration = tuple[int, str]  # (version, sql)

_NAME = re.compile(r"^(\d+)_.+\.sql$")


async def open_db(path: Path) -> aiosqlite.Connection:
    db = await aiosqlite.connect(path)
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA journal_mode=WAL")
    await db.execute("PRAGMA foreign_keys=ON")
    await db.execute("PRAGMA busy_timeout=5000")
    return db


def load_migrations() -> list[Migration]:
    found: list[Migration] = []
    for entry in resources.files("snug.storage").joinpath("migrations").iterdir():
        match = _NAME.match(entry.name)
        if match:
            found.append((int(match.group(1)), entry.read_text(encoding="utf-8")))
    found.sort()
    versions = [version for version, _ in found]
    if versions != list(range(1, len(versions) + 1)):
        raise RuntimeError(f"migrations must be numbered 1..N without gaps, got {versions}")
    return found


async def schema_version(db: aiosqlite.Connection) -> int:
    async with db.execute("PRAGMA user_version") as cursor:
        row = await cursor.fetchone()
    return row[0]


async def migrate(db: aiosqlite.Connection, migrations: list[Migration] | None = None) -> int:
    """Apply pending migrations and return the resulting schema version."""
    migrations = load_migrations() if migrations is None else migrations
    current = await schema_version(db)
    for version, sql in migrations:
        if version <= current:
            continue
        try:
            # executescript commits any open transaction first, so the BEGIN has to
            # be part of the script itself.
            await db.executescript(f"BEGIN;\n{sql}\nPRAGMA user_version = {version};\nCOMMIT;")
        except Exception:
            await db.rollback()
            raise
        current = version
    return current
