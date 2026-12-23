"""Reads and writes of the ``jobs`` table.

Every state change is a guarded UPDATE (``WHERE state IN <legal sources>``), so a
late or duplicate result can never overwrite a job that already reached a final
state. A result and its request-log row are written in one transaction: either
both land or neither does.
"""

import asyncio
import uuid

import aiosqlite

from snug.domain.llm import LLMRequest, LLMResult
from snug.jobs.models import FINAL_STATES, Job, JobState, sources_for
from snug.storage.clock import utcnow_iso
from snug.storage.request_log import RequestLogEntry, insert_entry


def _placeholders(items: list) -> str:
    return ", ".join("?" for _ in items)


def _to_job(row: aiosqlite.Row) -> Job:
    return Job(
        id=row["id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        endpoint=row["endpoint"],
        model=row["model"],
        request=LLMRequest.model_validate_json(row["request"]),
        state=JobState(row["state"]),
        batch_id=row["batch_id"],
        custom_id=row["custom_id"],
        result=LLMResult.model_validate_json(row["result"]) if row["result"] else None,
        error=row["error"],
        attempts=row["attempts"],
        purpose=row["purpose"],
        external_ref=row["external_ref"],
    )


class JobRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self._db = db
        # The app shares one connection between the worker and the HTTP routes.
        # Without the lock, one coroutine's commit or rollback could land in the
        # middle of another's multi-statement write.
        self._lock = asyncio.Lock()

    async def enqueue(self, request: LLMRequest) -> Job:
        now = utcnow_iso()
        job_id = uuid.uuid4().hex
        async with self._lock:
            await self._db.execute(
                "INSERT INTO jobs (id, created_at, updated_at, endpoint, model, request,"
                " state, purpose, external_ref) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    now,
                    now,
                    request.provider,
                    request.model,
                    request.model_dump_json(),
                    JobState.QUEUED.value,
                    request.meta.purpose,
                    request.meta.external_ref,
                ),
            )
            await self._db.commit()
        job = await self.get(job_id)
        assert job is not None
        return job

    async def get(self, job_id: str) -> Job | None:
        async with self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)) as cursor:
            row = await cursor.fetchone()
        return _to_job(row) if row else None

    async def list(self, state: JobState | None = None, limit: int = 100) -> list[Job]:
        query, params = "SELECT * FROM jobs", []
        if state is not None:
            query += " WHERE state = ?"
            params.append(state.value)
        query += " ORDER BY created_at DESC, id LIMIT ?"
        params.append(limit)
        async with self._db.execute(query, params) as cursor:
            return [_to_job(row) async for row in cursor]

    async def queued(self) -> list[Job]:
        """Queued jobs, oldest first. The worker groups them by endpoint and model."""
        async with self._db.execute(
            "SELECT * FROM jobs WHERE state = 'queued' ORDER BY created_at, id"
        ) as cursor:
            return [_to_job(row) async for row in cursor]

    async def submitted_batches(self) -> list[tuple[str, str]]:
        """(endpoint, batch_id) of every batch with jobs still waiting on a result."""
        async with self._db.execute(
            "SELECT DISTINCT endpoint, batch_id FROM jobs"
            " WHERE state = 'submitted' AND batch_id IS NOT NULL ORDER BY endpoint, batch_id"
        ) as cursor:
            return [(row["endpoint"], row["batch_id"]) async for row in cursor]

    async def in_batch(self, batch_id: str) -> list[Job]:
        async with self._db.execute(
            "SELECT * FROM jobs WHERE batch_id = ? ORDER BY created_at, id", (batch_id,)
        ) as cursor:
            return [_to_job(row) async for row in cursor]

    async def mark_submitted(self, job_ids: list[str], batch_id: str) -> int:
        """queued -> submitted for these jobs. A job's custom_id is its own id.

        Jobs that left ``queued`` in the meantime (cancelled while the batch was
        being sent) are skipped. Returns how many were moved.
        """
        if not job_ids:
            return 0
        async with self._lock:
            cursor = await self._db.execute(
                "UPDATE jobs SET state = 'submitted', batch_id = ?, custom_id = id,"
                " attempts = attempts + 1, updated_at = ?"
                f" WHERE state = 'queued' AND id IN ({_placeholders(job_ids)})",
                (batch_id, utcnow_iso(), *job_ids),
            )
            await self._db.commit()
            return cursor.rowcount

    async def finish(
        self,
        job_id: str,
        state: JobState,
        *,
        result: LLMResult | None = None,
        error: str | None = None,
        log: RequestLogEntry | None = None,
    ) -> bool:
        """Move a job to a final state, storing its result or error and (optionally)
        its request-log row in the same transaction.

        Returns False, changing nothing, if the move is not legal from the job's
        current state: a result arriving for a job that was cancelled, or a result
        collected twice, is simply discarded.
        """
        if state not in FINAL_STATES:
            raise ValueError(f"{state} is not a final state")
        sources = [s.value for s in sources_for(state)]
        async with self._lock:
            try:
                cursor = await self._db.execute(
                    "UPDATE jobs SET state = ?, result = ?, error = ?, updated_at = ?"
                    f" WHERE id = ? AND state IN ({_placeholders(sources)})",
                    (
                        state.value,
                        result.model_dump_json() if result else None,
                        error,
                        utcnow_iso(),
                        job_id,
                        *sources,
                    ),
                )
                if cursor.rowcount == 0:
                    await self._db.rollback()
                    return False
                if log is not None:
                    await insert_entry(self._db, log)
                await self._db.commit()
            except BaseException:  # includes task cancellation
                await self._db.rollback()
                raise
            return True

    async def cancel(self, job_id: str) -> bool:
        return await self.finish(job_id, JobState.CANCELLED)
