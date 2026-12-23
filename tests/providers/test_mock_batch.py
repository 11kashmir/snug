import pytest

from snug.domain.llm import LLMRequest, Message
from snug.providers.base import BatchEntry, BatchStatus
from snug.providers.errors import InvalidRequestError, NotSupportedError
from snug.providers.mock import MockAdapter


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def entries(*ids):
    return [
        BatchEntry(
            custom_id=i,
            request=LLMRequest(
                provider="mock", model="m", messages=[Message(role="user", content=f"q {i}")]
            ),
        )
        for i in ids
    ]


@pytest.fixture
def clock():
    return FakeClock()


async def test_batch_completes_after_its_duration(clock):
    adapter = MockAdapter(batch_duration=60, clock=clock)
    batch_id = await adapter.submit_batch(entries("a", "b"))

    progress = await adapter.poll_batch(batch_id)
    assert progress.status is BatchStatus.IN_PROGRESS
    assert not progress.status.is_final
    with pytest.raises(InvalidRequestError):
        await adapter.fetch_batch_results(batch_id)

    clock.now += 60
    progress = await adapter.poll_batch(batch_id)
    assert progress.status is BatchStatus.COMPLETED
    assert (progress.total, progress.completed, progress.failed) == (2, 2, 0)

    items = {i.custom_id: i for i in await adapter.fetch_batch_results(batch_id)}
    assert items["a"].result.text == "mock reply to: q a"
    assert items["a"].result.mode == "batch"


async def test_partial_failure_inside_a_completed_batch(clock):
    adapter = MockAdapter(batch_duration=1, fail_custom_ids=frozenset({"b"}), clock=clock)
    batch_id = await adapter.submit_batch(entries("a", "b"))
    clock.now += 1

    progress = await adapter.poll_batch(batch_id)
    assert progress.status is BatchStatus.COMPLETED
    assert (progress.completed, progress.failed) == (1, 1)

    items = {i.custom_id: i for i in await adapter.fetch_batch_results(batch_id)}
    assert items["a"].result is not None and items["a"].error_type is None
    assert items["b"].result is None and items["b"].error_type == "invalid_request"


async def test_failed_batch(clock):
    adapter = MockAdapter(batch_duration=5, batch_outcome="fail", clock=clock)
    batch_id = await adapter.submit_batch(entries("a"))
    clock.now += 5
    progress = await adapter.poll_batch(batch_id)
    assert progress.status is BatchStatus.FAILED
    assert progress.error


async def test_expiring_batch_stays_in_progress_until_its_deadline(clock):
    adapter = MockAdapter(
        batch_duration=10, batch_outcome="expire", batch_expires_after=100, clock=clock
    )
    batch_id = await adapter.submit_batch(entries("a"))

    clock.now += 50  # past batch_duration, before the deadline
    assert (await adapter.poll_batch(batch_id)).status is BatchStatus.IN_PROGRESS
    clock.now += 50
    assert (await adapter.poll_batch(batch_id)).status is BatchStatus.EXPIRED


async def test_cancel(clock):
    adapter = MockAdapter(clock=clock)
    batch_id = await adapter.submit_batch(entries("a"))
    await adapter.cancel_batch(batch_id)
    assert (await adapter.poll_batch(batch_id)).status is BatchStatus.CANCELLED


async def test_cancel_not_supported_mimics_openrouter(clock):
    adapter = MockAdapter(cancel_supported=False, clock=clock)
    batch_id = await adapter.submit_batch(entries("a"))
    with pytest.raises(NotSupportedError):
        await adapter.cancel_batch(batch_id)
    assert (await adapter.poll_batch(batch_id)).status is BatchStatus.IN_PROGRESS


async def test_submit_validation_and_unknown_batch():
    adapter = MockAdapter()
    with pytest.raises(InvalidRequestError):
        await adapter.submit_batch([])
    with pytest.raises(InvalidRequestError):
        await adapter.submit_batch(entries("a", "a"))
    with pytest.raises(InvalidRequestError):
        await adapter.poll_batch("nope")
