"""The request log: one row per provider call, live or batch."""

from typing import Literal

import aiosqlite
from pydantic import BaseModel

from snug.domain.llm import LLMRequest, LLMResult
from snug.storage.clock import utcnow_iso


class RequestLogEntry(BaseModel):
    created_at: str
    endpoint: str
    model: str
    mode: Literal["live", "batch"]
    purpose: str
    external_ref: str | None = None
    job_id: str | None = None  # set for batch rows
    provider_request_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: int | None = None
    status: str  # normalised finish reason, or "error"
    error_type: str | None = None

    @classmethod
    def from_result(
        cls, request: LLMRequest, result: LLMResult, *, job_id: str | None = None
    ) -> "RequestLogEntry":
        return cls(
            created_at=utcnow_iso(),
            endpoint=request.provider,
            model=request.model,
            mode=result.mode,
            purpose=request.meta.purpose,
            external_ref=request.meta.external_ref,
            job_id=job_id,
            provider_request_id=result.provider_request_id,
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            cache_read_tokens=result.usage.cache_read_tokens,
            cache_write_tokens=result.usage.cache_write_tokens,
            latency_ms=result.latency_ms,
            status=result.finish_reason.value,
        )

    @classmethod
    def from_error(
        cls,
        request: LLMRequest,
        mode: Literal["live", "batch"],
        error_type: str,
        *,
        job_id: str | None = None,
        latency_ms: int | None = None,
    ) -> "RequestLogEntry":
        return cls(
            created_at=utcnow_iso(),
            endpoint=request.provider,
            model=request.model,
            mode=mode,
            purpose=request.meta.purpose,
            external_ref=request.meta.external_ref,
            job_id=job_id,
            latency_ms=latency_ms,
            status="error",
            error_type=error_type,
        )


async def usage_totals(db: aiosqlite.Connection) -> list[dict]:
    """All-time call and token totals per provider, model, mode and purpose."""
    query = """
        SELECT endpoint AS provider, model, mode, purpose,
               COUNT(*) AS calls,
               SUM(status = 'error') AS errors,
               SUM(input_tokens) AS input_tokens,
               SUM(output_tokens) AS output_tokens,
               SUM(cache_read_tokens) AS cache_read_tokens,
               SUM(cache_write_tokens) AS cache_write_tokens
        FROM request_log
        GROUP BY endpoint, model, mode, purpose
        ORDER BY endpoint, model, mode, purpose
    """
    async with db.execute(query) as cursor:
        return [dict(row) async for row in cursor]


async def insert_entry(db: aiosqlite.Connection, entry: RequestLogEntry) -> None:
    """Insert a row without committing, so callers can make it part of a larger
    transaction (batch rows are written in the same transaction as the job result)."""
    data = entry.model_dump()
    columns = ", ".join(data)
    placeholders = ", ".join(f":{name}" for name in data)
    await db.execute(f"INSERT INTO request_log ({columns}) VALUES ({placeholders})", data)
