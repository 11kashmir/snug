import json

import httpx
import pytest

from snug.domain.llm import LLMRequest, Message
from snug.providers.base import BatchEntry, BatchStatus
from snug.providers.config import Capabilities, EndpointConfig
from snug.providers.errors import InvalidRequestError, NotSupportedError, OutOfCreditsError
from snug.providers.openrouter_batch import OpenRouterBatchAdapter


def adapter(handler):
    config = EndpointConfig(
        kind="openai_compatible",
        base_url="https://example.test/api/v1",
        capabilities=Capabilities(batch=True),
    )
    return OpenRouterBatchAdapter(config, httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def entry(custom_id, model="some/model"):
    request = LLMRequest(provider="b", model=model, messages=[Message(role="user", content="hi")])
    return BatchEntry(custom_id=custom_id, request=request)


async def test_submit_puts_requests_last_and_does_not_ask_for_streaming():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(202, json={"id": "batch_1", "status": "validating"})

    assert await adapter(handler).submit_batch([entry("a"), entry("b")]) == "batch_1"
    assert seen["url"] == "https://example.test/api/v1/batches"
    assert list(seen["body"]) == ["endpoint", "model", "requests"]
    assert seen["body"]["requests"][0] == {
        "custom_id": "a",
        "body": {"model": "some/model", "messages": [{"role": "user", "content": "hi"}]},
    }


async def test_submit_refuses_mixed_models_without_calling():
    def handler(request):
        raise AssertionError("should not be called")

    with pytest.raises(InvalidRequestError):
        await adapter(handler).submit_batch([entry("a", "one"), entry("b", "two")])


async def test_submit_out_of_credits():
    body = {"error": {"code": 402, "message": "no credits"}}
    with pytest.raises(OutOfCreditsError):
        await adapter(lambda r: httpx.Response(402, json=body)).submit_batch([entry("a")])


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("validating", BatchStatus.IN_PROGRESS),
        ("finalizing", BatchStatus.IN_PROGRESS),
        ("completed", BatchStatus.COMPLETED),
        ("failed", BatchStatus.FAILED),
        ("expired", BatchStatus.EXPIRED),
        ("cancelled", BatchStatus.CANCELLED),
        ("something-new", BatchStatus.IN_PROGRESS),
    ],
)
async def test_poll_maps_statuses(status, expected):
    body = {"status": status, "request_counts": {"total": 2, "completed": 1, "failed": 1}}
    progress = await adapter(lambda r: httpx.Response(200, json=body)).poll_batch("batch_1")
    assert (progress.status, progress.total, progress.failed) == (expected, 2, 1)


async def test_results_follow_pages_and_separate_errors():
    ok = {
        "custom_id": "a",
        "error": None,
        "response": {
            "status_code": 200,
            "body": {
                "id": "gen-batch-1",
                "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        },
    }
    bad = {
        "custom_id": "b",
        "response": None,
        "error": {"error_type": "invalid_request", "message": "nope"},
    }

    def handler(request):
        if "cursor" not in request.url.params:
            return httpx.Response(200, json={"data": [ok], "has_more": True, "next_cursor": "c2"})
        assert request.url.params["cursor"] == "c2"
        return httpx.Response(200, json={"data": [bad], "has_more": False, "next_cursor": None})

    first, second = await adapter(handler).fetch_batch_results("batch_1")

    assert (first.result.text, first.result.mode) == ("hello", "batch")
    assert (first.result.usage.input_tokens, first.result.usage.output_tokens) == (4, 2)
    assert first.result.latency_ms is None
    assert (second.result, second.error_type, second.error_message) == (
        None,
        "invalid_request",
        "nope",
    )


async def test_expired_results_are_reported_as_gone():
    body = {"error": {"code": 410, "message": "gone"}}
    with pytest.raises(InvalidRequestError) as caught:
        await adapter(lambda r: httpx.Response(410, json=body)).fetch_batch_results("batch_1")
    assert caught.value.status == 410


async def test_cancel_refused_by_provider_is_not_supported():
    body = {"error": {"code": 409, "message": "provider has no cancel"}}
    with pytest.raises(NotSupportedError):
        await adapter(lambda r: httpx.Response(409, json=body)).cancel_batch("batch_1")
