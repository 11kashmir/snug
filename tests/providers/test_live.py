import pytest

from snug.domain.llm import LLMRequest, Message
from snug.providers.base import StreamDone, TextChunk
from snug.providers.config import Capabilities, ConfigError, EndpointConfig, ProvidersConfig
from snug.providers.errors import (
    AuthenticationError,
    ProviderUnavailableError,
    RateLimitedError,
)
from snug.providers.live import LiveService
from snug.providers.mock import MockAdapter
from snug.storage.db import migrate, open_db

CONFIG = ProvidersConfig(
    providers={
        "mock": EndpointConfig(kind="mock", models=["m"], capabilities=Capabilities(streaming=True))
    }
)


@pytest.fixture
async def db(tmp_path):
    connection = await open_db(tmp_path / "test.db")
    await migrate(connection)
    yield connection
    await connection.close()


class Scripted(MockAdapter):
    """Fails with each scripted error in turn, then behaves like the mock."""

    def __init__(self, *errors, after_text=False):
        super().__init__(reply="one two")
        self.errors = list(errors)
        self.after_text = after_text

    async def stream(self, request):
        error = self.errors.pop(0) if self.errors else None
        if error and not self.after_text:
            raise error
        async for event in super().stream(request):
            yield event
            if error:
                raise error


def service(db, adapter, delays=None):
    async def sleep(seconds):
        if delays is not None:
            delays.append(seconds)

    return LiveService(CONFIG, {"mock": adapter}, db, sleep=sleep)


def request(model="m"):
    return LLMRequest(provider="mock", model=model, messages=[Message(role="user", content="hi")])


async def statuses(db):
    async with db.execute("SELECT status, error_type FROM request_log ORDER BY id") as cursor:
        return [(row["status"], row["error_type"]) async for row in cursor]


async def test_success_is_logged_once(db):
    events = [e async for e in service(db, Scripted()).stream(request())]
    assert isinstance(events[-1], StreamDone)
    assert await statuses(db) == [("stop", None)]


async def test_retries_before_the_first_text_and_logs_each_attempt(db):
    delays = []
    adapter = Scripted(RateLimitedError("slow"), ProviderUnavailableError("down"))
    events = [e async for e in service(db, adapter, delays).stream(request())]

    assert "".join(e.text for e in events if isinstance(e, TextChunk)) == "one two"
    assert delays == [1.0, 2.0]
    assert await statuses(db) == [
        ("error", "rate_limited"),
        ("error", "provider_unavailable"),
        ("stop", None),
    ]


async def test_gives_up_after_max_attempts(db):
    adapter = Scripted(*[RateLimitedError("slow")] * 3)
    with pytest.raises(RateLimitedError):
        [e async for e in service(db, adapter).stream(request())]
    assert len(await statuses(db)) == 3


@pytest.mark.parametrize(
    ("adapter", "error"),
    [
        (Scripted(AuthenticationError("bad key")), AuthenticationError),
        (Scripted(ProviderUnavailableError("cut"), after_text=True), ProviderUnavailableError),
    ],
)
async def test_no_retry_for_permanent_errors_or_after_text(db, adapter, error):
    delays = []
    with pytest.raises(error):
        [e async for e in service(db, adapter, delays).stream(request())]
    assert delays == []
    assert len(await statuses(db)) == 1


async def test_closing_the_stream_early_is_logged_as_cancelled(db):
    stream = service(db, Scripted()).stream(request())
    await anext(stream)
    await stream.aclose()
    assert await statuses(db) == [("error", "cancelled")]


async def test_unlisted_model_is_refused_without_a_call(db):
    with pytest.raises(ConfigError):
        [e async for e in service(db, Scripted()).stream(request("other"))]
    assert await statuses(db) == []
