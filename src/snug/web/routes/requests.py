"""Dev API for sending ready-made requests."""

import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from snug.domain.llm import LLMRequest
from snug.providers.base import TextChunk
from snug.providers.config import ConfigError
from snug.providers.errors import NotSupportedError, ProviderError
from snug.providers.live import LiveService

log = logging.getLogger("snug.web")
router = APIRouter(prefix="/api/requests")


def _sse(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"


def _error(error_type: str, message: str) -> str:
    return _sse("error", json.dumps({"type": error_type, "message": message}))


async def _events(service: LiveService, body: LLMRequest) -> AsyncIterator[str]:
    try:
        async for event in service.stream(body):
            if isinstance(event, TextChunk):
                yield _sse("text", json.dumps({"text": event.text}))
            else:
                yield _sse("done", event.result.model_dump_json())
    except ProviderError as exc:
        yield _error(exc.error_type, exc.message)
    except Exception:
        log.exception("live request failed")
        yield _error("unknown", "internal error, see the server log")


@router.post("/live")
async def live(body: LLMRequest, request: Request) -> StreamingResponse:
    service: LiveService = request.app.state.live
    try:
        service.check(body)
    except (ConfigError, NotSupportedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StreamingResponse(_events(service, body), media_type="text/event-stream")
