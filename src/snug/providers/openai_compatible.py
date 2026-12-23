"""Adapter for OpenAI-compatible chat completions, written against OpenRouter.

Notes from the OpenRouter docs (read 2026-12-24):
- Usage arrives by itself in the last stream chunk; there is no flag to request it.
  That chunk repeats the finish_reason.
- Lines starting with ":" are keep-alive comments.
- Errors after HTTP 200 arrive inside a chunk or body as a top-level ``error``
  (non-streaming may also put it in ``choices[0].error``).
- The docs do not say whether ``prompt_tokens`` includes cache *writes*. We assume
  it does, like cache reads. TODO: confirm with a live smoke test.

Live calls only so far; batch is not implemented.
"""

import json
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from snug.domain.llm import FinishReason, LLMRequest, LLMResult, Usage
from snug.providers.base import Adapter, StreamDone, StreamEvent, TextChunk
from snug.providers.config import EndpointConfig
from snug.providers.errors import (
    AuthenticationError,
    ContentFilteredError,
    InvalidRequestError,
    OutOfCreditsError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitedError,
)

# ``read`` is the longest allowed silence between chunks, not a total time limit.
DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)

_FINISH = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "content_filter": FinishReason.FILTERED,
    "error": FinishReason.ERROR,
}


def error_for(status: int | None, message: str, error_type: str | None) -> ProviderError:
    """Turn an OpenRouter error into one of our error types.

    ``status`` is the HTTP status, or ``error.code`` for errors inside a 200.
    ``error_type`` is OpenRouter's ``error.metadata.error_type``, often absent.
    """
    match status:
        case 401:
            return AuthenticationError(status=status, message=message, raw=error_type)
        case 402:
            return OutOfCreditsError(status=status, message=message, raw=error_type)
        case 403 if error_type in ("content_policy_violation", "refusal"):
            return ContentFilteredError(status=status, message=message, raw=error_type)
        case 403:  # permissions, guardrail or spending limit
            return AuthenticationError(status=status, message=message, raw=error_type)
        case 400 | 404 | 410:  # when polling, the worker reads 404/410 as "batch is gone"
            return InvalidRequestError(status=status, message=message, raw=error_type)
        case 408 | 504:
            return ProviderTimeoutError(status=status, message=message, raw=error_type)
        case 429:
            return RateLimitedError(status=status, message=message, raw=error_type)
        case 500 | 502 | 503:
            return ProviderUnavailableError(status=status, message=message, raw=error_type)
        case _:
            return ProviderError(status=status, message=message, raw=error_type)


@contextmanager
def _network_errors() -> Iterator[None]:
    try:
        yield
    except httpx.TimeoutException as exc:
        raise ProviderTimeoutError(f"timed out: {type(exc).__name__}") from exc
    except httpx.TransportError as exc:
        raise ProviderUnavailableError(f"connection failed: {type(exc).__name__}") from exc


def _usage(raw: dict[str, Any]) -> Usage:
    details = raw.get("prompt_tokens_details") or {}
    read = details.get("cached_tokens") or 0
    written = details.get("cache_write_tokens") or 0
    return Usage(
        input_tokens=max((raw.get("prompt_tokens") or 0) - read - written, 0),
        output_tokens=raw.get("completion_tokens") or 0,
        cache_read_tokens=read,
        cache_write_tokens=written,
    )


class OpenAICompatibleAdapter(Adapter):
    def __init__(self, config: EndpointConfig, client: httpx.AsyncClient) -> None:
        self.capabilities = config.capabilities
        self._config = config
        self._client = client

    # ---- request ----

    def _body(self, request: LLMRequest, *, stream: bool) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [m.model_dump() for m in request.messages]
        offset = 0
        if request.system is not None:
            messages.insert(0, {"role": "system", "content": request.system})
            offset = 1

        if self.capabilities.prompt_caching:
            for hint in request.cache_hints:
                index = 0 if hint.after_message is None else hint.after_message + offset
                if hint.after_message is None and not offset:
                    continue  # no system text to mark
                if 0 <= index < len(messages) and isinstance(messages[index]["content"], str):
                    messages[index]["content"] = [
                        {
                            "type": "text",
                            "text": messages[index]["content"],
                            "cache_control": {"type": "ephemeral"},
                        }
                    ]

        body: dict[str, Any] = {"model": request.model, "messages": messages, "stream": stream}
        body.update(request.params.model_dump(exclude_none=True))
        return body

    def _request_args(self, request: LLMRequest, *, stream: bool) -> dict[str, Any]:
        headers = dict(self._config.headers)
        key = self._config.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return {
            "url": f"{(self._config.base_url or '').rstrip('/')}/chat/completions",
            "headers": headers,
            "json": self._body(request, stream=stream),
            "timeout": DEFAULT_TIMEOUT,
        }

    # ---- errors ----

    def _error(self, status: int | None, error: Any) -> ProviderError:
        error = error if isinstance(error, dict) else {"message": str(error)}
        message = str(error.get("message") or f"HTTP {status}")
        key = self._config.api_key()
        if key:
            message = message.replace(key, "[redacted]")
        error_type = (error.get("metadata") or {}).get("error_type")
        return error_for(status, message, error_type)

    def _check_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        try:
            error = response.json()["error"]
        except (ValueError, KeyError, TypeError):
            error = {"message": response.text[:500]}
        raise self._error(response.status_code, error)

    def _check_payload(self, data: dict[str, Any]) -> None:
        """Raise for an error delivered inside a successful response."""
        choices = data.get("choices") or [{}]
        error = data.get("error") or choices[0].get("error")
        if error:
            code = error.get("code") if isinstance(error, dict) else None
            raise self._error(code if isinstance(code, int) else None, error)

    # ---- calls ----

    def _result(
        self, text: str, finish: str | None, native: str | None, usage: dict, id_: str | None, t0
    ) -> LLMResult:
        return LLMResult(
            text=text,
            finish_reason=_FINISH.get(finish or "", FinishReason.OTHER),
            raw_finish_reason=native or finish,
            usage=_usage(usage),
            provider_request_id=id_,
            latency_ms=int((time.monotonic() - t0) * 1000),
        )

    async def complete(self, request: LLMRequest) -> LLMResult:
        started = time.monotonic()
        with _network_errors():
            response = await self._client.post(**self._request_args(request, stream=False))
        self._check_status(response)
        try:
            data = response.json()
            self._check_payload(data)
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderUnavailableError("unreadable response from provider") from exc
        return self._result(
            text,
            choice.get("finish_reason"),
            choice.get("native_finish_reason"),
            data.get("usage") or {},
            data.get("id"),
            started,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        started = time.monotonic()
        parts: list[str] = []
        finish = native = request_id = None
        usage: dict[str, Any] = {}
        done = False

        args = self._request_args(request, stream=True)
        with _network_errors():
            # Leaving this block, including on cancellation, closes the connection,
            # which stops generation and billing on providers that support it.
            async with self._client.stream("POST", **args) as response:
                if not response.is_success:
                    await response.aread()
                    self._check_status(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue  # blank separators and ": keep-alive" comments
                    payload = line.removeprefix("data:").strip()
                    if payload == "[DONE]":
                        done = True
                        break
                    try:
                        data = json.loads(payload)
                    except ValueError as exc:
                        raise ProviderUnavailableError("unreadable stream chunk") from exc
                    self._check_payload(data)
                    request_id = data.get("id") or request_id
                    usage = data.get("usage") or usage
                    for choice in data.get("choices") or []:
                        finish = choice.get("finish_reason") or finish
                        native = choice.get("native_finish_reason") or native
                        text = (choice.get("delta") or {}).get("content")
                        if text:
                            parts.append(text)
                            yield TextChunk(text=text)

        if not done:
            raise ProviderUnavailableError("stream ended before the reply was complete")
        yield StreamDone(
            result=self._result("".join(parts), finish, native, usage, request_id, started)
        )
