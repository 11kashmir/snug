"""The background worker: submits queued jobs as batches, polls them, collects results.

All progress lives in the ``jobs`` table, so a restart needs no recovery step: the
next tick finds every ``submitted`` batch and polls it. The only in-memory state
is when each batch or group is next due, which is safe to lose.

Known limit: a crash between a provider accepting a batch and ``mark_submitted``
leaves the jobs ``queued``, so they are sent again on restart.
"""

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from itertools import groupby

from snug.jobs.models import Job, JobState
from snug.jobs.repository import JobRepository
from snug.providers.base import Adapter, BatchEntry, BatchItem, BatchProgress, BatchStatus
from snug.providers.errors import (
    RETRYABLE,
    InvalidRequestError,
    OutOfCreditsError,
    ProviderError,
)
from snug.storage.request_log import RequestLogEntry

log = logging.getLogger("snug.jobs")

Listener = Callable[[str, JobState], None]  # (job_id, final state)

# A batch that ended without results, and what that means for its jobs.
_ENDED = {
    BatchStatus.FAILED: (JobState.FAILED, "batch_failed"),
    BatchStatus.EXPIRED: (JobState.EXPIRED, "batch_expired"),
    BatchStatus.CANCELLED: (JobState.CANCELLED, "batch_cancelled"),
}

# Poll errors that mean the batch will never be readable again.
_GONE = (404, 410)


def backoff_delay(base: float, failures: int) -> float:
    """Seconds to wait before retrying after ``failures`` consecutive errors (>= 1).

    ``base`` is the normal poll interval in seconds.
    """
    # The exponent is capped too: a huge 2**n cannot be converted to float.
    return min(base * 2 ** min(failures, 16), 1800)


class Worker:
    def __init__(
        self,
        repo: JobRepository,
        adapters: Mapping[str, Adapter],
        *,
        poll_interval: float = 60.0,
        tick_interval: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._repo = repo
        self._adapters = adapters
        self._poll_interval = poll_interval
        self._tick_interval = tick_interval
        self._clock = clock
        self.listeners: list[Listener] = []

        # Keys are (endpoint, model) for submitting and batch_id for polling.
        self._next_due: dict[object, float] = {}
        self._failures: dict[object, int] = {}

        # A manual flush and the loop must not both send the same queued jobs.
        self._submit_lock = asyncio.Lock()
        self._poll_lock = asyncio.Lock()

        self._task: asyncio.Task | None = None
        self._stopping = asyncio.Event()

    # ---- lifecycle ----

    def start(self) -> None:
        self._stopping.clear()
        self._task = asyncio.create_task(self._run(), name="snug-worker")

    async def stop(self) -> None:
        """Finish the current tick, then stop. Cancelling mid-collection is avoided."""
        self._stopping.set()
        if self._task is not None:
            await self._task
            self._task = None

    async def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                await self.run_once()
            except Exception:
                log.exception("worker tick failed")
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=self._tick_interval)
            except TimeoutError:
                pass

    async def run_once(self) -> None:
        await self.submit_queued()
        await self.poll_submitted()

    async def flush(self) -> None:
        """Submit queued jobs now, ignoring any backoff."""
        await self.submit_queued(force=True)

    # ---- scheduling ----

    def _is_due(self, key: object) -> bool:
        return self._clock() >= self._next_due.get(key, 0.0)

    def _succeeded(self, key: object, wait: float = 0.0) -> None:
        self._failures.pop(key, None)
        self._next_due[key] = self._clock() + wait

    def _back_off(self, key: object) -> None:
        self._failures[key] = self._failures.get(key, 0) + 1
        self._next_due[key] = self._clock() + backoff_delay(
            self._poll_interval, self._failures[key]
        )

    # ---- submit ----

    async def submit_queued(self, *, force: bool = False) -> None:
        async with self._submit_lock:

            def group_key(job: Job) -> tuple[str, str]:
                return job.endpoint, job.model

            # sorted() is stable, so jobs stay oldest-first within each group.
            jobs = sorted(await self._repo.queued(), key=group_key)
            for key, group in groupby(jobs, key=group_key):
                if not (force or self._is_due(key)):
                    continue
                try:
                    await self._submit_group(key, list(group))
                except Exception:
                    # An unmapped error must not stop other groups, or polling.
                    log.exception("could not submit to %s/%s", *key)
                    self._back_off(key)

    async def _submit_group(self, key: tuple[str, str], jobs: list[Job]) -> None:
        endpoint, model = key
        adapter = self._adapters.get(endpoint)
        if adapter is None or not adapter.capabilities.batch:
            reason = f"endpoint {endpoint!r} is not configured for batch"
            await self._fail_unsent(jobs, "not_supported", reason)
            return

        entries = [BatchEntry(custom_id=job.id, request=job.request) for job in jobs]
        try:
            batch_id = await adapter.submit_batch(entries)
        except (*RETRYABLE, OutOfCreditsError) as exc:
            # Nothing was accepted. Running out of credits is fixed by topping up,
            # so those jobs wait in the queue too.
            log.warning("submit to %s/%s failed, will retry: %s", endpoint, model, exc.message)
            self._back_off(key)
            return
        except ProviderError as exc:
            await self._fail_unsent(jobs, exc.error_type, exc.message)
            return

        moved = await self._repo.mark_submitted([job.id for job in jobs], batch_id)
        self._succeeded(key)
        # Give the provider one poll interval before asking about the new batch.
        self._succeeded(batch_id, self._poll_interval)
        log.info("submitted batch %s with %d jobs to %s/%s", batch_id, moved, endpoint, model)

    async def _fail_unsent(self, jobs: list[Job], error_type: str, message: str) -> None:
        for job in jobs:
            entry = RequestLogEntry.from_error(job.request, "batch", error_type, job_id=job.id)
            await self._finish(job, JobState.FAILED, error=message, log=entry)

    # ---- poll and collect ----

    async def poll_submitted(self) -> None:
        async with self._poll_lock:
            for endpoint, batch_id in await self._repo.submitted_batches():
                if not self._is_due(batch_id):
                    continue
                try:
                    await self._poll_batch(endpoint, batch_id)
                except Exception:
                    # One bad batch must not stop the others from being collected.
                    log.exception("could not poll batch %s", batch_id)
                    self._back_off(batch_id)

    async def _poll_batch(self, endpoint: str, batch_id: str) -> None:
        adapter = self._adapters.get(endpoint)
        if adapter is None:
            # Probably a providers.yaml edit. Keep the jobs: the batch is paid for.
            log.warning("batch %s: endpoint %r is not configured", batch_id, endpoint)
            self._succeeded(batch_id, self._poll_interval)
            return

        try:
            progress = await adapter.poll_batch(batch_id)
            if progress.status is BatchStatus.COMPLETED:
                items = await adapter.fetch_batch_results(batch_id)
                await self._collect(batch_id, items)
            elif progress.status.is_final:
                await self._end(batch_id, progress)
        except InvalidRequestError as exc:
            if exc.status not in _GONE:
                raise
            for job in await self._pending(batch_id):
                entry = RequestLogEntry.from_error(
                    job.request, "batch", exc.error_type, job_id=job.id
                )
                await self._finish(job, JobState.FAILED, error=exc.message, log=entry)
            return
        except ProviderError as exc:
            # Anything else, even a bad API key, can be fixed without losing the batch.
            log.warning("batch %s poll failed, will retry: %s", batch_id, exc.message)
            self._back_off(batch_id)
            return

        self._succeeded(batch_id, self._poll_interval)

    async def _pending(self, batch_id: str) -> list[Job]:
        jobs = await self._repo.in_batch(batch_id)
        return [job for job in jobs if job.state is JobState.SUBMITTED]

    async def _collect(self, batch_id: str, items: list[BatchItem]) -> None:
        by_id = {item.custom_id: item for item in items}
        for job in await self._pending(batch_id):
            item = by_id.get(job.custom_id)
            if item is not None and item.result is not None:
                entry = RequestLogEntry.from_result(job.request, item.result, job_id=job.id)
                await self._finish(job, JobState.COMPLETED, result=item.result, log=entry)
                continue
            error_type = (item.error_type if item else None) or "unknown"
            message = (item.error_message if item else None) or "no result returned for request"
            entry = RequestLogEntry.from_error(job.request, "batch", error_type, job_id=job.id)
            await self._finish(job, JobState.FAILED, error=message, log=entry)

    async def _end(self, batch_id: str, progress: BatchProgress) -> None:
        state, error_type = _ENDED[progress.status]
        message = progress.error or f"batch {progress.status.value}"
        for job in await self._pending(batch_id):
            entry = RequestLogEntry.from_error(job.request, "batch", error_type, job_id=job.id)
            await self._finish(job, state, error=message, log=entry)

    # ---- completion signal ----

    async def _finish(self, job: Job, state: JobState, **fields) -> None:
        if not await self._repo.finish(job.id, state, **fields):
            return  # already final, e.g. cancelled while the batch was running
        log.info("job %s %s", job.id, state.value)
        for listener in self.listeners:
            try:
                listener(job.id, state)
            except Exception:
                log.exception("job listener failed")
