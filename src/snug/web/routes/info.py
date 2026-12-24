"""Read-only dev API: what can be sent to, and what has been used."""

from fastapi import APIRouter, Request
from pydantic import BaseModel

from snug.providers.config import Capabilities, ProvidersConfig
from snug.storage.request_log import usage_totals

router = APIRouter(prefix="/api")


class ProviderInfo(BaseModel):
    """What the API exposes about an endpoint. Fields are listed one by one so that
    nothing secret (key names, custom headers) can appear by being added to config."""

    name: str
    kind: str
    models: list[str]
    capabilities: Capabilities


@router.get("/providers")
async def list_providers(request: Request) -> list[ProviderInfo]:
    config: ProvidersConfig = request.app.state.providers
    return [
        ProviderInfo(name=name, kind=e.kind, models=e.models, capabilities=e.capabilities)
        for name, e in config.providers.items()
    ]


@router.get("/usage")
async def usage(request: Request) -> list[dict]:
    return await usage_totals(request.app.state.db)
