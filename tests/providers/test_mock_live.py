import pytest

from snug.domain.llm import FinishReason, LLMRequest, Message
from snug.providers.base import Adapter, BatchEntry, StreamDone, TextChunk
from snug.providers.errors import NotSupportedError, RateLimitedError
from snug.providers.mock import MockAdapter


def request(text="hello there"):
    return LLMRequest(provider="mock", model="m", messages=[Message(role="user", content=text)])


async def test_stream_yields_chunks_then_done_with_usage():
    events = [e async for e in MockAdapter().stream(request("hello there"))]
    chunks = [e for e in events if isinstance(e, TextChunk)]
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert "".join(c.text for c in chunks) == done.result.text == "mock reply to: hello there"
    assert done.result.finish_reason is FinishReason.STOP
    assert done.result.usage.input_tokens == 2
    assert done.result.usage.output_tokens == 5
    assert done.result.mode == "live"


async def test_complete_matches_stream_result():
    adapter = MockAdapter(reply="fixed")
    assert (await adapter.complete(request())).text == "fixed"


async def test_configured_error_is_raised_by_live_calls():
    adapter = MockAdapter(error=RateLimitedError("slow down", status=429))
    with pytest.raises(RateLimitedError):
        await adapter.complete(request())
    with pytest.raises(RateLimitedError):
        [e async for e in adapter.stream(request())]


async def test_adapter_without_batch_raises_not_supported():
    class LiveOnly(Adapter):
        async def stream(self, request):
            yield StreamDone(result=await self.complete(request))

        async def complete(self, request):
            return await MockAdapter().complete(request)

    adapter = LiveOnly()
    with pytest.raises(NotSupportedError):
        await adapter.submit_batch([BatchEntry(custom_id="a", request=request())])
    with pytest.raises(NotSupportedError):
        await adapter.poll_batch("x")
    with pytest.raises(NotSupportedError):
        await adapter.cancel_batch("x")
