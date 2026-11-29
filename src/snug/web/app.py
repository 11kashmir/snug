"""FastAPI app factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from snug import __version__
from snug.config import Settings, get_settings
from snug.storage.db import migrate, open_db

log = logging.getLogger("snug")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=settings.log_level)
        log.info("starting snug, data dir %s", settings.data_dir)
        settings.data_dir.expanduser().mkdir(parents=True, exist_ok=True)
        db = await open_db(settings.db_path)
        try:
            await migrate(db)
            app.state.db = db
            # Step 1: start the job worker here and stop it after the yield.
            yield
        finally:
            await db.close()
            log.info("snug stopped")

    app = FastAPI(title="Snug", version=__version__, lifespan=lifespan)
    app.state.settings = settings

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    return app
