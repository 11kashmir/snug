"""Live requests: validation, retries and the request log around an adapter's stream.

Retries happen only before the first text arrives, because a stream cannot be
resumed. Every attempt is a provider call, so every attempt gets a log row.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

import aiosqlite
import anyio

from snug.domain.llm import LLMRequest
from snug.providers.base import Adapter, StreamDone, StreamEvent, TextChunk
from snug.providers.config import ProvidersConfig
from snug.providers.errors import RETRYABLE, NotSupportedError, ProviderError
from snug.storage.request_log import RequestLogEntry, insert_entry

log = logging.getLogger("snug.providers")


class LiveService:
    def __init__(
        self,
        config: ProvidersConfig,
        adapters: Mapping[str, Adapter],
        db: aiosqlite.Connection,
        *,
        max_attempts: int = 3,
        first_delay: float = 1.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        """``db`` must not be shared with code that runs multi-statement transactions."""
        self._config = config
        self._adapters = adapters
        self._db = db
        self._lock = asyncio.Lock()
        self._max_attempts = max_attempts
        self._first_delay = first_delay
        self._sleep = sleep

    def check(self, request: LLMRequest) -> Adapter:
        """Raise ConfigError or NotSupportedError before anything is sent."""
        endpoint = self._config.check_model(request.provider, request.model)
        endpoint.api_key()
        adapter = self._adapters.get(request.provider)
        if adapter is None or not adapter.capabilities.streaming:
            raise NotSupportedError(f"endpoint {request.provider!r} does not support streaming")
        return adapter

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        adapter = self.check(request)
        for attempt in range(1, self._max_attempts + 1):
            started = time.monotonic()
            sent_text = logged = False
            try:
                async for event in adapter.stream(request):
                    if isinstance(event, TextChunk):
                        sent_text = True
                    elif isinstance(event, StreamDone):
                        await self._log(RequestLogEntry.from_result(request, event.result))
                        logged = True
                    yield event
                return
            except ProviderError as exc:
                await self._log_failure(request, exc.error_type, started)
                logged = True
                retry = isinstance(exc, RETRYABLE) and not sent_text
                if not retry or attempt == self._max_attempts:
                    raise
                delay = self._first_delay * 2 ** (attempt - 1)
                log.warning("%s: %s, retrying in %ss", request.provider, exc.error_type, delay)
            except BaseException as exc:
                # The client went away (cancel or close), or something unexpected broke.
                if not logged:
                    cancelled = isinstance(exc, (asyncio.CancelledError, GeneratorExit))
                    await self._log_failure(
                        request, "cancelled" if cancelled else "unknown", started
                    )
                raise
            await self._sleep(delay)

    async def _log_failure(self, request: LLMRequest, error_type: str, started: float) -> None:
        latency = int((time.monotonic() - started) * 1000)
        await self._log(RequestLogEntry.from_error(request, "live", error_type, latency_ms=latency))

    async def _log(self, entry: RequestLogEntry) -> None:
        # Shielded so that a disconnecting client cannot cancel the log write.
        with anyio.CancelScope(shield=True):
            async with self._lock:
                await insert_entry(self._db, entry)
                await self._db.commit()
