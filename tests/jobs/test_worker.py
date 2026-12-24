"""Worker tests on the mock adapter. A fake clock drives both, so nothing sleeps."""

import asyncio

import pytest

from snug.domain.llm import LLMRequest, Message
from snug.jobs.models import JobState
from snug.jobs.repository import JobRepository
from snug.jobs.worker import Worker, backoff_delay
from snug.providers.errors import (
    AuthenticationError,
    InvalidRequestError,
    OutOfCreditsError,
    ProviderUnavailableError,
    RateLimitedError,
)
from snug.providers.mock import MockAdapter
from snug.storage.db import migrate, open_db


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
async def db(tmp_path):
    connection = await open_db(tmp_path / "test.db")
    await migrate(connection)
    yield connection
    await connection.close()


@pytest.fixture
def repo(db):
    return JobRepository(db)


def request(text="hi", model="m", provider="mock"):
    return LLMRequest(provider=provider, model=model, messages=[Message(role="user", content=text)])


def mock(clock, **kwargs):
    return MockAdapter(clock=clock, batch_duration=100, **kwargs)


def worker(repo, adapter, clock):
    return Worker(repo, {"mock": adapter}, poll_interval=60, clock=clock)


async def log_rows(db):
    async with db.execute("SELECT * FROM request_log ORDER BY id") as cursor:
        return [dict(row) async for row in cursor]


async def test_groups_by_model_and_collects_results(repo, db, clock):
    w = worker(repo, mock(clock), clock)
    events = []
    w.listeners.append(lambda job_id, state: events.append((job_id, state)))
    a = await repo.enqueue(request("a", model="one"))
    b = await repo.enqueue(request("b", model="two"))
    c = await repo.enqueue(request("c", model="one"))

    await w.run_once()
    jobs = {j.id: j for j in await repo.list()}
    assert jobs[a.id].batch_id == jobs[c.id].batch_id != jobs[b.id].batch_id

    clock.now += 100
    await w.run_once()

    done = await repo.get(a.id)
    assert done.state is JobState.COMPLETED
    assert done.result.text == "mock reply to: a"
    assert len(await log_rows(db)) == 3
    assert sorted(events) == sorted((j.id, JobState.COMPLETED) for j in (a, b, c))


async def test_batch_is_not_polled_before_the_poll_interval(repo, clock):
    adapter = MockAdapter(clock=clock, batch_duration=1)
    w = worker(repo, adapter, clock)
    job = await repo.enqueue(request())
    await w.run_once()

    clock.now += 30
    await w.run_once()
    assert (await repo.get(job.id)).state is JobState.SUBMITTED

    clock.now += 30
    await w.run_once()
    assert (await repo.get(job.id)).state is JobState.COMPLETED


async def test_a_new_worker_collects_batches_left_in_flight(repo, clock):
    adapter = mock(clock)
    job = await repo.enqueue(request())
    await worker(repo, adapter, clock).run_once()

    clock.now += 100
    await worker(repo, adapter, clock).run_once()  # as after a restart

    assert (await repo.get(job.id)).state is JobState.COMPLETED


async def test_partial_failure(repo, db, clock):
    good = await repo.enqueue(request("good"))
    bad = await repo.enqueue(request("bad"))
    w = worker(repo, mock(clock, fail_custom_ids=frozenset({bad.id})), clock)

    await w.run_once()
    clock.now += 100
    await w.run_once()

    assert (await repo.get(good.id)).state is JobState.COMPLETED
    failed = await repo.get(bad.id)
    assert failed.state is JobState.FAILED and failed.error
    assert sorted(r["status"] for r in await log_rows(db)) == ["error", "stop"]


@pytest.mark.parametrize(
    ("outcome", "state", "error_type"),
    [("fail", JobState.FAILED, "batch_failed"), ("expire", JobState.EXPIRED, "batch_expired")],
)
async def test_batch_ending_without_results(repo, db, clock, outcome, state, error_type):
    w = worker(repo, mock(clock, batch_outcome=outcome, batch_expires_after=200), clock)
    job = await repo.enqueue(request())
    await w.run_once()

    clock.now += 200
    await w.run_once()

    assert (await repo.get(job.id)).state is state
    assert [r["error_type"] for r in await log_rows(db)] == [error_type]


async def test_job_cancelled_in_flight_stays_cancelled(repo, clock):
    w = worker(repo, mock(clock), clock)
    keep = await repo.enqueue(request("keep"))
    dropped = await repo.enqueue(request("dropped"))
    await w.run_once()
    await repo.cancel(dropped.id)

    clock.now += 100
    await w.run_once()

    assert (await repo.get(keep.id)).state is JobState.COMPLETED
    cancelled = await repo.get(dropped.id)
    assert cancelled.state is JobState.CANCELLED and cancelled.result is None


async def test_concurrent_flushes_submit_each_job_once(repo, clock):
    adapter = mock(clock)
    w = worker(repo, adapter, clock)
    job = await repo.enqueue(request())

    await asyncio.gather(w.flush(), w.flush(), w.run_once())

    assert (await repo.get(job.id)).attempts == 1
    assert len(adapter._batches) == 1


async def test_endpoint_without_batch_fails_the_job(repo, clock):
    w = worker(repo, mock(clock), clock)
    job = await repo.enqueue(request(provider="elsewhere"))
    await w.run_once()

    failed = await repo.get(job.id)
    assert failed.state is JobState.FAILED and "not configured" in failed.error


async def test_rejected_submit_fails_the_job(repo, clock):
    class Rejecting(MockAdapter):
        async def submit_batch(self, entries):
            raise InvalidRequestError("bad model", status=400)

    w = worker(repo, Rejecting(), clock)
    job = await repo.enqueue(request())
    await w.run_once()

    assert (await repo.get(job.id)).error == "bad model"


async def test_batch_the_provider_no_longer_has_fails_the_job(repo, clock):
    job = await repo.enqueue(request())
    await worker(repo, mock(clock), clock).run_once()

    # A fresh mock knows nothing about the batch and answers 404.
    await worker(repo, mock(clock), clock).run_once()

    assert (await repo.get(job.id)).state is JobState.FAILED


def test_backoff_doubles_from_the_poll_interval_and_is_capped():
    assert [backoff_delay(60, n) for n in (1, 2, 3, 4)] == [120, 240, 480, 960]
    assert backoff_delay(60, 5) == 1800
    assert backoff_delay(60.0, 5000) == 1800


class Flaky(MockAdapter):
    """Raises ``submit_error`` / ``poll_error`` while they are set."""

    submit_error = poll_error = None
    submits = polls = 0

    async def submit_batch(self, entries):
        self.submits += 1
        if self.submit_error:
            raise self.submit_error
        return await super().submit_batch(entries)

    async def poll_batch(self, batch_id):
        self.polls += 1
        if self.poll_error:
            raise self.poll_error
        return await super().poll_batch(batch_id)


async def test_retryable_submit_error_keeps_jobs_queued_and_backs_off(repo, db, clock):
    adapter = Flaky(clock=clock)
    adapter.submit_error = RateLimitedError("slow down", status=429)
    w = worker(repo, adapter, clock)
    job = await repo.enqueue(request())

    await w.run_once()
    assert (await repo.get(job.id)).state is JobState.QUEUED
    assert await log_rows(db) == []

    clock.now += 119
    await w.run_once()
    assert adapter.submits == 1

    clock.now += 1
    await w.run_once()  # second failure: the wait doubles to 240
    clock.now += 239
    await w.run_once()
    assert adapter.submits == 2

    adapter.submit_error = None
    await w.flush()  # a manual flush ignores the backoff
    assert (await repo.get(job.id)).state is JobState.SUBMITTED


@pytest.mark.parametrize(
    "error",
    [
        ProviderUnavailableError("down", status=503),
        AuthenticationError("bad key", status=401),
        InvalidRequestError("not ready", status=409),
    ],
)
async def test_recoverable_poll_errors_keep_the_batch(repo, clock, error):
    adapter = Flaky(clock=clock, batch_duration=1)
    w = worker(repo, adapter, clock)
    job = await repo.enqueue(request())
    await w.run_once()

    adapter.poll_error = error
    clock.now += 60
    await w.run_once()
    assert (await repo.get(job.id)).state is JobState.SUBMITTED

    adapter.poll_error = None
    clock.now += 119
    await w.run_once()
    assert adapter.polls == 1

    clock.now += 1
    await w.run_once()
    assert (await repo.get(job.id)).state is JobState.COMPLETED


async def test_out_of_credits_keeps_jobs_queued_until_topped_up(repo, db, clock):
    adapter = Flaky(clock=clock)
    adapter.submit_error = OutOfCreditsError("top up", status=402)
    w = worker(repo, adapter, clock)
    job = await repo.enqueue(request())

    await w.run_once()
    assert (await repo.get(job.id)).state is JobState.QUEUED
    assert await log_rows(db) == []

    adapter.submit_error = None
    clock.now += 120
    await w.run_once()
    assert (await repo.get(job.id)).state is JobState.SUBMITTED


async def test_unexpected_submit_error_does_not_stall_collection(repo, clock):
    adapter = Flaky(clock=clock, batch_duration=1)
    w = worker(repo, adapter, clock)
    in_flight = await repo.enqueue(request("first"))
    await w.run_once()

    adapter.submit_error = ConnectionError("raw network error")
    waiting = await repo.enqueue(request("second", model="other"))
    clock.now += 60
    await w.run_once()

    assert (await repo.get(in_flight.id)).state is JobState.COMPLETED
    assert (await repo.get(waiting.id)).state is JobState.QUEUED


async def test_start_and_stop(repo, clock):
    sent = asyncio.Event()

    class Signalling(MockAdapter):
        async def submit_batch(self, entries):
            sent.set()
            return await super().submit_batch(entries)

    w = Worker(repo, {"mock": Signalling(clock=clock)}, tick_interval=0.01, clock=clock)
    job = await repo.enqueue(request())

    w.start()
    async with asyncio.timeout(2):
        await sent.wait()
        await w.stop()  # lets the current tick finish recording the batch

    assert (await repo.get(job.id)).state is JobState.SUBMITTED
