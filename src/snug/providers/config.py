"""Parsing and validation of ``providers.yaml``.

Live and batch access to a provider are separate endpoint entries. Higher layers
check ``capabilities`` rather than the provider's name or kind.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError


class ConfigError(Exception):
    """providers.yaml is missing, malformed, or refers to something undefined."""


class Capabilities(BaseModel):
    streaming: bool = False
    batch: bool = False
    prompt_caching: bool = False
    cache_ttls: list[str] = Field(default_factory=list)


class EndpointConfig(BaseModel):
    kind: Literal["openai_compatible", "anthropic", "mock"]
    base_url: str | None = None
    api_key_env: str | None = None  # name of the env var; the key is never stored here
    headers: dict[str, str] = Field(default_factory=dict)
    models: list[str] = Field(default_factory=list)
    capabilities: Capabilities = Field(default_factory=Capabilities)

    def api_key(self, environ: Mapping[str, str] | None = None) -> str | None:
        """Read this endpoint's key from the environment. None if it needs no key."""
        if self.api_key_env is None:
            return None
        environ = os.environ if environ is None else environ
        key = environ.get(self.api_key_env)
        if not key:
            raise ConfigError(f"environment variable {self.api_key_env} is not set")
        return key


class ProvidersConfig(BaseModel):
    providers: dict[str, EndpointConfig] = Field(default_factory=dict)

    def endpoint(self, name: str) -> EndpointConfig:
        try:
            return self.providers[name]
        except KeyError:
            raise ConfigError(f"unknown provider endpoint {name!r}") from None

    def check_model(self, endpoint: str, model: str) -> EndpointConfig:
        """Return the endpoint if it lists ``model``, else raise ConfigError."""
        config = self.endpoint(endpoint)
        if model not in config.models:
            raise ConfigError(f"model {model!r} is not listed under endpoint {endpoint!r}")
        return config


def load_providers(path: Path) -> ProvidersConfig:
    try:
        raw = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        raise ConfigError(f"{path} not found; run `snug init`") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    try:
        return ProvidersConfig.model_validate(raw or {})
    except ValidationError as exc:
        raise ConfigError(f"{path} is invalid:\n{exc}") from exc
