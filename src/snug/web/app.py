"""FastAPI app factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from snug import __version__
from snug.config import Settings, get_settings
from snug.jobs.repository import JobRepository
from snug.jobs.worker import Worker
from snug.providers.config import ProvidersConfig, load_providers
from snug.providers.live import LiveService
from snug.providers.registry import build_adapters
from snug.storage.db import migrate, open_db
from snug.web.routes import info, jobs, requests

log = logging.getLogger("snug")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=settings.log_level)
        log.info("starting snug, data dir %s", settings.data_dir)
        settings.data_dir.expanduser().mkdir(parents=True, exist_ok=True)
        if settings.providers_file.exists():
            providers = load_providers(settings.providers_file)
        else:
            log.warning("%s not found; run `snug init`", settings.providers_file)
            providers = ProvidersConfig()

        db = await open_db(settings.db_path)
        log_db = None
        try:
            await migrate(db)
            app.state.db = db
            # The live request log gets its own connection, so its commits can
            # never land inside a job transaction on the main one.
            log_db = await open_db(settings.db_path)
            async with httpx.AsyncClient() as client:
                adapters = build_adapters(providers, client)
                app.state.live = LiveService(providers, adapters, log_db)
                app.state.providers = providers
                app.state.jobs = JobRepository(db)
                app.state.worker = Worker(
                    app.state.jobs, adapters, poll_interval=settings.poll_interval
                )
                app.state.worker.start()
                try:
                    yield
                finally:
                    # Before the HTTP client and database close.
                    await app.state.worker.stop()
        finally:
            if log_db is not None:
                await log_db.close()
            await db.close()
            log.info("snug stopped")

    app = FastAPI(title="Snug", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.include_router(requests.router)
    app.include_router(jobs.router)
    app.include_router(info.router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    return app
