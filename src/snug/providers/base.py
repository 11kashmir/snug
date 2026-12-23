"""The adapter interface. Adapters stay thin: they translate between the neutral
request/result model and one provider's API, and nothing more."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from snug.domain.llm import LLMRequest, LLMResult
from snug.providers.config import Capabilities
from snug.providers.errors import NotSupportedError


class TextChunk(BaseModel):
    type: Literal["text"] = "text"
    text: str


class StreamDone(BaseModel):
    type: Literal["done"] = "done"
    result: LLMResult


StreamEvent = TextChunk | StreamDone


class BatchStatus(StrEnum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"  # finished; individual requests may still have errors
    FAILED = "failed"
    EXPIRED = "expired"
    CANCELLED = "cancelled"

    @property
    def is_final(self) -> bool:
        return self is not BatchStatus.IN_PROGRESS


class BatchEntry(BaseModel):
    custom_id: str  # unique within the batch; results are matched on it
    request: LLMRequest


class BatchProgress(BaseModel):
    status: BatchStatus
    total: int = 0
    completed: int = 0
    failed: int = 0
    error: str | None = None


class BatchItem(BaseModel):
    """One request's outcome inside a finished batch: a result or an error."""

    custom_id: str
    result: LLMResult | None = None
    error_type: str | None = None
    error_message: str | None = None


class Adapter(ABC):
    capabilities: Capabilities

    @abstractmethod
    def stream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        """Live call. Yields TextChunk events, then one StreamDone with usage."""

    @abstractmethod
    async def complete(self, request: LLMRequest) -> LLMResult:
        """Live call without streaming."""

    async def submit_batch(self, entries: list[BatchEntry]) -> str:
        """Send requests as one provider batch. Returns the provider batch id."""
        raise NotSupportedError("this endpoint does not support batch")

    async def poll_batch(self, batch_id: str) -> BatchProgress:
        raise NotSupportedError("this endpoint does not support batch")

    async def fetch_batch_results(self, batch_id: str) -> list[BatchItem]:
        raise NotSupportedError("this endpoint does not support batch")

    async def cancel_batch(self, batch_id: str) -> None:
        raise NotSupportedError("this endpoint does not support cancelling batches")
