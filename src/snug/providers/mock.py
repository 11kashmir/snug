"""Deterministic, free adapter used by the test suite and later for UI work.

Streams canned text with a configurable delay. Batches complete, fail or expire
on a configurable schedule, driven by an injectable clock so tests never sleep.
"""

import asyncio
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Literal

from snug.domain.llm import FinishReason, LLMRequest, LLMResult, Usage
from snug.providers.base import (
    Adapter,
    BatchEntry,
    BatchItem,
    BatchProgress,
    BatchStatus,
    StreamDone,
    StreamEvent,
    TextChunk,
)
from snug.providers.config import Capabilities
from snug.providers.errors import InvalidRequestError, NotSupportedError, ProviderError

BatchOutcome = Literal["complete", "fail", "expire"]


@dataclass
class _Batch:
    entries: list[BatchEntry]
    submitted_at: float
    cancelled: bool = False


@dataclass
class MockAdapter(Adapter):
    reply: str | None = None  # fixed reply; default echoes the last user message
    delay: float = 0.0  # seconds between streamed chunks
    error: ProviderError | None = None  # raised by every live call when set

    batch_duration: float = 60.0  # seconds until a batch reaches its outcome
    batch_outcome: BatchOutcome = "complete"
    batch_expires_after: float = 120.0  # for outcome "expire"
    fail_custom_ids: frozenset[str] = frozenset()  # requests that error inside a batch
    cancel_supported: bool = True  # False mimics OpenRouter, which has no cancel
    clock: Callable[[], float] = time.monotonic

    capabilities: Capabilities = field(
        default_factory=lambda: Capabilities(streaming=True, batch=True)
    )
    _batches: dict[str, _Batch] = field(default_factory=dict)

    # ---- live ----

    def _text_for(self, request: LLMRequest) -> str:
        if self.reply is not None:
            return self.reply
        last_user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        return f"mock reply to: {last_user}"

    def _result(self, request: LLMRequest, text: str, mode: Literal["live", "batch"]) -> LLMResult:
        prompt_words = sum(len(m.content.split()) for m in request.messages)
        return LLMResult(
            text=text,
            finish_reason=FinishReason.STOP,
            raw_finish_reason="mock_stop",
            usage=Usage(input_tokens=prompt_words, output_tokens=len(text.split())),
            provider_request_id="mock-request",
            mode=mode,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        if self.error:
            raise self.error
        text = self._text_for(request)
        for chunk in re.findall(r"\S+\s*", text):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield TextChunk(text=chunk)
        yield StreamDone(result=self._result(request, text, "live"))

    async def complete(self, request: LLMRequest) -> LLMResult:
        if self.error:
            raise self.error
        return self._result(request, self._text_for(request), "live")

    # ---- batch ----

    def _batch_status(self, batch: _Batch, now: float) -> BatchStatus:
        """Where a batch is at time ``now``.

        Inputs: ``batch.cancelled``, ``now - batch.submitted_at``, and the config
        fields ``batch_duration``, ``batch_outcome`` and ``batch_expires_after``.
        """

        if batch.cancelled:
            return BatchStatus.CANCELLED

        elapsed_time = now - batch.submitted_at

        if self.batch_outcome == "expire":
            # A provider that never finishes: in progress until the deadline passes.
            if elapsed_time >= self.batch_expires_after:
                return BatchStatus.EXPIRED
            return BatchStatus.IN_PROGRESS

        if elapsed_time < self.batch_duration:
            return BatchStatus.IN_PROGRESS

        if self.batch_outcome == "complete":
            return BatchStatus.COMPLETED
        return BatchStatus.FAILED

    def _get(self, batch_id: str) -> _Batch:
        try:
            return self._batches[batch_id]
        except KeyError:
            raise InvalidRequestError(f"unknown batch {batch_id!r}", status=404) from None

    async def submit_batch(self, entries: list[BatchEntry]) -> str:
        ids = [e.custom_id for e in entries]
        if not entries or len(set(ids)) != len(ids):
            raise InvalidRequestError("batch needs at least one request and unique custom_ids")
        batch_id = f"mock-batch-{len(self._batches) + 1}"
        self._batches[batch_id] = _Batch(entries=entries, submitted_at=self.clock())
        return batch_id

    async def poll_batch(self, batch_id: str) -> BatchProgress:
        batch = self._get(batch_id)
        status = self._batch_status(batch, self.clock())
        total = len(batch.entries)
        if status is BatchStatus.COMPLETED:
            failed = sum(e.custom_id in self.fail_custom_ids for e in batch.entries)
            return BatchProgress(
                status=status, total=total, completed=total - failed, failed=failed
            )
        error = "mock batch failed" if status is BatchStatus.FAILED else None
        return BatchProgress(status=status, total=total, error=error)

    async def fetch_batch_results(self, batch_id: str) -> list[BatchItem]:
        batch = self._get(batch_id)
        if self._batch_status(batch, self.clock()) is not BatchStatus.COMPLETED:
            raise InvalidRequestError("batch has no results yet", status=409)
        items = []
        for entry in batch.entries:
            if entry.custom_id in self.fail_custom_ids:
                items.append(
                    BatchItem(
                        custom_id=entry.custom_id,
                        error_type=InvalidRequestError.error_type,
                        error_message="mock request failed inside batch",
                    )
                )
            else:
                text = self._text_for(entry.request)
                items.append(
                    BatchItem(
                        custom_id=entry.custom_id,
                        result=self._result(entry.request, text, "batch"),
                    )
                )
        return items

    async def cancel_batch(self, batch_id: str) -> None:
        if not self.cancel_supported:
            raise NotSupportedError("this endpoint does not support cancelling batches")
        self._get(batch_id).cancelled = True
