"""Against fake HTTP responses shaped like the OpenRouter docs describe."""

import json

import httpx
import pytest

from snug.domain.llm import (
    CacheHint,
    FinishReason,
    GenerationParams,
    LLMRequest,
    Message,
)
from snug.providers.base import StreamDone
from snug.providers.config import Capabilities, EndpointConfig
from snug.providers.errors import ProviderError, ProviderTimeoutError, ProviderUnavailableError
from snug.providers.openai_compatible import OpenAICompatibleAdapter

USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 7,
    "prompt_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 10},
}


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")


def adapter(handler, **capabilities):
    config = EndpointConfig(
        kind="openai_compatible",
        base_url="https://example.test/api/v1",
        api_key_env="TEST_KEY",
        capabilities=Capabilities(**capabilities),
    )
    return OpenAICompatibleAdapter(
        config, httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


def request(**kwargs):
    return LLMRequest(
        provider="openrouter",
        model="some/model",
        messages=[Message(role="user", content="hi")],
        **kwargs,
    )


def sse(*chunks, done=True):
    lines = [": OPENROUTER PROCESSING", ""]
    for chunk in chunks:
        lines += [f"data: {json.dumps(chunk)}", ""]
    if done:
        lines += ["data: [DONE]", ""]
    return httpx.Response(200, text="\n".join(lines))


def delta(text=None, finish=None, **extra):
    choice = {"delta": {"content": text} if text else {}, "finish_reason": finish}
    return {"id": "gen-1", "choices": [choice], **extra}


async def test_complete_sends_the_request_and_parses_usage():
    seen = {}

    def handler(http_request):
        seen["url"] = str(http_request.url)
        seen["auth"] = http_request.headers["Authorization"]
        seen["body"] = json.loads(http_request.content)
        choice = {"message": {"content": "hello"}, "finish_reason": "length"}
        return httpx.Response(200, json={"id": "gen-1", "choices": [choice], "usage": USAGE})

    result = await adapter(handler).complete(
        request(system="be brief", params=GenerationParams(max_tokens=5, stop=["x"]))
    )

    assert seen["url"] == "https://example.test/api/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"] == {
        "model": "some/model",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ],
        "stream": False,
        "max_tokens": 5,
        "stop": ["x"],
    }
    assert (result.text, result.finish_reason) == ("hello", FinishReason.LENGTH)
    assert result.usage.input_tokens == 30
    assert result.usage.cache_read_tokens == 60
    assert result.usage.cache_write_tokens == 10
    assert result.provider_request_id == "gen-1"


@pytest.mark.parametrize(("caching", "marked"), [(True, True), (False, False)])
async def test_cache_hints_only_apply_when_the_endpoint_caches(caching, marked):
    seen = {}

    def handler(http_request):
        seen["messages"] = json.loads(http_request.content)["messages"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    await adapter(handler, prompt_caching=caching).complete(
        request(system="lore", cache_hints=[CacheHint()])
    )

    content = seen["messages"][0]["content"]
    assert isinstance(content, list) is marked
    if marked:
        assert content[0]["cache_control"] == {"type": "ephemeral"}


async def test_stream_skips_comments_and_reads_usage_from_the_last_chunk():
    def handler(http_request):
        return sse(
            delta("Hel"), delta("lo"), delta(finish="stop"), delta(finish="stop", usage=USAGE)
        )

    events = [e async for e in adapter(handler).stream(request())]

    assert [e.text for e in events[:-1]] == ["Hel", "lo"]
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.result.text == "Hello"
    assert done.result.finish_reason is FinishReason.STOP
    assert done.result.usage.output_tokens == 7


async def test_truncated_stream_is_an_error_after_the_partial_text():
    events = []
    with pytest.raises(ProviderUnavailableError):
        async for event in adapter(lambda r: sse(delta("Hel"), done=False)).stream(request()):
            events.append(event)
    assert [e.text for e in events] == ["Hel"]


@pytest.mark.parametrize(
    ("status", "error_type", "expected"),
    [
        (400, None, "invalid_request"),
        (401, None, "authentication"),
        (402, None, "out_of_credits"),
        (403, "content_policy_violation", "content_filtered"),
        (403, "refusal", "content_filtered"),
        (403, "permission_denied", "authentication"),
        (403, None, "authentication"),
        (404, None, "invalid_request"),
        (408, None, "timeout"),
        (410, None, "invalid_request"),
        (429, None, "rate_limited"),
        (500, None, "provider_unavailable"),
        (502, None, "provider_unavailable"),
        (503, None, "provider_unavailable"),
        (504, None, "timeout"),
        (418, None, "unknown"),
    ],
)
async def test_http_errors_are_mapped_and_the_key_is_redacted(status, error_type, expected):
    body = {"error": {"code": status, "message": "nope sk-test"}}
    if error_type:
        body["error"]["metadata"] = {"error_type": error_type}
    subject = adapter(lambda r: httpx.Response(status, json=body))

    with pytest.raises(ProviderError) as completed:
        await subject.complete(request())
    with pytest.raises(ProviderError) as streamed:
        [e async for e in subject.stream(request())]

    for caught in (completed.value, streamed.value):
        assert (caught.error_type, caught.status) == (expected, status)
        assert caught.message == "nope [redacted]"


async def test_error_inside_a_200_stream_is_raised_after_the_partial_text():
    failure = {"error": {"code": 502, "message": "upstream died"}, "choices": []}
    events = []
    with pytest.raises(ProviderUnavailableError):
        async for event in adapter(lambda r: sse(delta("Hel"), failure)).stream(request()):
            events.append(event)
    assert [e.text for e in events] == ["Hel"]


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (httpx.ConnectError("no route"), ProviderUnavailableError),
        (httpx.ReadTimeout("silence"), ProviderTimeoutError),
    ],
)
async def test_network_failures_are_mapped(raised, expected):
    def handler(http_request):
        raise raised

    with pytest.raises(expected):
        await adapter(handler).complete(request())
    with pytest.raises(expected):
        [e async for e in adapter(handler).stream(request())]
