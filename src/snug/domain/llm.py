from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class GenerationParams(BaseModel):
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: list[str] | None = None


class CacheHint(BaseModel):
    """A cache breakpoint. ``after_message`` is an index into the request's messages;
    None means right after the system text. Adapters without caching ignore hints."""

    after_message: int | None = None


class RequestMeta(BaseModel):
    """Stored in the log, never sent to the provider."""

    purpose: str = "test"  # turn, summary, test, or free text
    external_ref: str | None = None  # e.g. a chat id


class LLMRequest(BaseModel):
    provider: str  # endpoint name from providers.yaml
    model: str
    system: str | None = None
    messages: list[Message]
    params: GenerationParams = Field(default_factory=GenerationParams)
    cache_hints: list[CacheHint] = Field(default_factory=list)
    meta: RequestMeta = Field(default_factory=RequestMeta)


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    FILTERED = "filtered"
    ERROR = "error"
    OTHER = "other"


class Usage(BaseModel):
    """Token counts, normalised across providers.

    ``input_tokens`` counts ONLY fresh, uncached input. Cache reads and writes are
    separate and additive. Providers disagree (Anthropic reports them separately,
    OpenAI-style APIs include cached tokens in the prompt total), so each adapter
    subtracts as needed before building this.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class LLMResult(BaseModel):
    text: str
    finish_reason: FinishReason
    raw_finish_reason: str | None = None
    usage: Usage = Field(default_factory=Usage)
    provider_request_id: str | None = None
    latency_ms: int | None = None
    mode: Literal["live", "batch"] = "live"
