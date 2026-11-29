import sqlite3

from snug.cli import init
from snug.config import Settings


def test_init_creates_data_dir_db_and_providers(tmp_path):
    settings = Settings(data_dir=tmp_path / "data")
    init(settings)
    assert settings.db_path.is_file()
    with sqlite3.connect(settings.db_path) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    assert {"jobs", "request_log"} <= tables
    assert settings.library_dir.is_dir()
    assert settings.providers_file.is_file()


def test_init_keeps_existing_providers_file(tmp_path):
    settings = Settings(data_dir=tmp_path / "data")
    init(settings)
    settings.providers_file.write_text("providers: {mine: true}\n")
    init(settings)
    assert "mine" in settings.providers_file.read_text()
