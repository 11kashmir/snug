import aiosqlite
import pytest

from snug.domain.llm import FinishReason, LLMRequest, LLMResult, Message, RequestMeta, Usage
from snug.jobs.models import JobState
from snug.jobs.repository import JobRepository
from snug.storage.db import migrate, open_db
from snug.storage.request_log import RequestLogEntry


@pytest.fixture
async def db(tmp_path):
    connection = await open_db(tmp_path / "test.db")
    await migrate(connection)
    yield connection
    await connection.close()


@pytest.fixture
def repo(db):
    return JobRepository(db)


def request(text="hi", model="m", provider="mock", purpose="test"):
    return LLMRequest(
        provider=provider,
        model=model,
        messages=[Message(role="user", content=text)],
        meta=RequestMeta(purpose=purpose, external_ref="chat-1"),
    )


def result(text="done"):
    return LLMResult(
        text=text,
        finish_reason=FinishReason.STOP,
        usage=Usage(input_tokens=3, output_tokens=5),
        mode="batch",
    )


async def count(db, table):
    async with db.execute(f"SELECT COUNT(*) FROM {table}") as cursor:
        return (await cursor.fetchone())[0]


async def submitted_job(repo, batch_id="b1"):
    job = await repo.enqueue(request())
    await repo.mark_submitted([job.id], batch_id)
    return job


async def test_enqueue_round_trips_the_request(repo):
    job = await repo.enqueue(request("hello", purpose="turn"))
    loaded = await repo.get(job.id)
    assert loaded.state is JobState.QUEUED
    assert loaded.request == request("hello", purpose="turn")
    assert (loaded.endpoint, loaded.model) == ("mock", "m")
    assert (loaded.purpose, loaded.external_ref) == ("turn", "chat-1")
    assert await repo.get("missing") is None


async def test_queued_is_oldest_first_and_list_filters_by_state(repo):
    first = await repo.enqueue(request("one"))
    second = await repo.enqueue(request("two"))
    await repo.cancel(second.id)

    assert [j.id for j in await repo.queued()] == [first.id]
    assert [j.id for j in await repo.list(JobState.CANCELLED)] == [second.id]
    assert len(await repo.list()) == 2


async def test_mark_submitted_sets_batch_and_custom_id(repo):
    job = await repo.enqueue(request())
    assert await repo.mark_submitted([job.id], "batch-1") == 1

    loaded = await repo.get(job.id)
    assert loaded.state is JobState.SUBMITTED
    assert (loaded.batch_id, loaded.custom_id, loaded.attempts) == ("batch-1", job.id, 1)
    assert await repo.submitted_batches() == [("mock", "batch-1")]
    assert [j.id for j in await repo.in_batch("batch-1")] == [job.id]


async def test_mark_submitted_skips_jobs_cancelled_in_the_meantime(repo):
    keep = await repo.enqueue(request("keep"))
    dropped = await repo.enqueue(request("dropped"))
    await repo.cancel(dropped.id)

    assert await repo.mark_submitted([keep.id, dropped.id], "b") == 1
    assert (await repo.get(dropped.id)).state is JobState.CANCELLED
    assert await repo.mark_submitted([], "b") == 0


async def test_finish_stores_result_and_log_row_together(repo, db):
    job = await submitted_job(repo)
    log = RequestLogEntry.from_result(job.request, result(), job_id=job.id)

    assert await repo.finish(job.id, JobState.COMPLETED, result=result(), log=log)

    loaded = await repo.get(job.id)
    assert loaded.state is JobState.COMPLETED
    assert loaded.result.text == "done"
    async with db.execute("SELECT * FROM request_log") as cursor:
        row = await cursor.fetchone()
    assert (row["job_id"], row["mode"], row["input_tokens"], row["output_tokens"]) == (
        job.id,
        "batch",
        3,
        5,
    )
    assert row["purpose"] == "test" and row["external_ref"] == "chat-1"


async def test_failed_log_write_rolls_back_the_state_change(repo, db):
    job = await submitted_job(repo)
    bad_log = RequestLogEntry.from_result(job.request, result(), job_id="no-such-job")

    with pytest.raises(aiosqlite.IntegrityError):
        await repo.finish(job.id, JobState.COMPLETED, result=result(), log=bad_log)

    loaded = await repo.get(job.id)
    assert loaded.state is JobState.SUBMITTED
    assert loaded.result is None
    assert await count(db, "request_log") == 0


async def test_result_for_a_cancelled_job_is_discarded(repo, db):
    job = await submitted_job(repo)
    assert await repo.cancel(job.id)

    log = RequestLogEntry.from_result(job.request, result(), job_id=job.id)
    assert not await repo.finish(job.id, JobState.COMPLETED, result=result(), log=log)

    loaded = await repo.get(job.id)
    assert loaded.state is JobState.CANCELLED and loaded.result is None
    assert await count(db, "request_log") == 0


async def test_collecting_twice_does_not_duplicate_the_result(repo, db):
    job = await submitted_job(repo)
    log = RequestLogEntry.from_result(job.request, result(), job_id=job.id)

    assert await repo.finish(job.id, JobState.COMPLETED, result=result(), log=log)
    assert not await repo.finish(job.id, JobState.COMPLETED, result=result("again"), log=log)

    assert (await repo.get(job.id)).result.text == "done"
    assert await count(db, "request_log") == 1


async def test_illegal_transitions(repo):
    queued = await repo.enqueue(request())
    # A queued job was never sent anywhere, so it cannot complete or expire.
    assert not await repo.finish(queued.id, JobState.COMPLETED, result=result())
    assert not await repo.finish(queued.id, JobState.EXPIRED)
    assert (await repo.get(queued.id)).state is JobState.QUEUED

    with pytest.raises(ValueError):
        await repo.finish(queued.id, JobState.SUBMITTED)


async def test_failed_and_expired_record_the_error(repo):
    failed = await submitted_job(repo, "b1")
    expired = await submitted_job(repo, "b2")

    assert await repo.finish(failed.id, JobState.FAILED, error="provider rejected it")
    assert await repo.finish(expired.id, JobState.EXPIRED, error="deadline passed")

    assert (await repo.get(failed.id)).error == "provider rejected it"
    assert (await repo.get(expired.id)).state is JobState.EXPIRED
    assert await repo.submitted_batches() == []


async def test_concurrent_finishes_settle_exactly_once(repo, db):
    import asyncio

    job = await submitted_job(repo)
    log = RequestLogEntry.from_result(job.request, result(), job_id=job.id)

    outcomes = await asyncio.gather(
        *[repo.finish(job.id, JobState.COMPLETED, result=result(), log=log) for _ in range(5)]
    )

    assert outcomes.count(True) == 1
    assert await count(db, "request_log") == 1
