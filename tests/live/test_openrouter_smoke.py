"""One tiny REAL request. Costs money, so it only runs when asked:

    SNUG_LIVE_TESTS=1 uv run pytest tests/live -v

Reads OPENROUTER_API_KEY from the environment or .env. SNUG_LIVE_MODEL overrides
the model.
"""

import os

import httpx
import pytest
from dotenv import load_dotenv

from snug.domain.llm import FinishReason, GenerationParams, LLMRequest, Message
from snug.providers.base import StreamDone
from snug.providers.config import Capabilities, EndpointConfig
from snug.providers.openai_compatible import OpenAICompatibleAdapter

pytestmark = pytest.mark.skipif(
    os.environ.get("SNUG_LIVE_TESTS") != "1", reason="set SNUG_LIVE_TESTS=1 to spend real money"
)

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"


async def test_openrouter_streams_a_reply_with_usage():
    load_dotenv()
    config = EndpointConfig(
        kind="openai_compatible",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        capabilities=Capabilities(streaming=True),
    )
    request = LLMRequest(
        provider="openrouter",
        model=os.environ.get("SNUG_LIVE_MODEL", DEFAULT_MODEL),
        messages=[Message(role="user", content="Say hi.")],
        # Low, but with room for the hidden reasoning some models do first.
        params=GenerationParams(max_tokens=300),
    )

    async with httpx.AsyncClient() as client:
        events = [e async for e in OpenAICompatibleAdapter(config, client).stream(request)]

    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.result.finish_reason in (FinishReason.STOP, FinishReason.LENGTH)
    assert done.result.usage.input_tokens > 0
    assert done.result.usage.output_tokens > 0
