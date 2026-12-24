"""Build adapters from ``providers.yaml``. The one place that maps ``kind`` to a class."""

import logging

import httpx

from snug.providers.base import Adapter
from snug.providers.config import ProvidersConfig
from snug.providers.mock import MockAdapter
from snug.providers.openai_compatible import OpenAICompatibleAdapter

log = logging.getLogger("snug.providers")


def build_adapters(config: ProvidersConfig, client: httpx.AsyncClient) -> dict[str, Adapter]:
    adapters: dict[str, Adapter] = {}
    for name, endpoint in config.providers.items():
        match endpoint.kind:
            case "openai_compatible":
                adapters[name] = OpenAICompatibleAdapter(endpoint, client)
            case "mock":
                adapters[name] = MockAdapter(capabilities=endpoint.capabilities)
            case _:
                log.warning("endpoint %r: kind %r is not supported yet", name, endpoint.kind)
    return adapters
