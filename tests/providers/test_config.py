import pytest

from snug.cli import PROVIDERS_TEMPLATE
from snug.providers.config import ConfigError, load_providers

SAMPLE = """\
providers:
  openrouter:
    kind: openai_compatible
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    models: [some/model]
    capabilities: {streaming: true}
  openrouter-batch:
    kind: openai_compatible
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    models: [some/model]
    capabilities: {batch: true}
"""


def write(tmp_path, text):
    path = tmp_path / "providers.yaml"
    path.write_text(text)
    return path


def test_live_and_batch_are_separate_endpoints(tmp_path):
    config = load_providers(write(tmp_path, SAMPLE))
    assert config.endpoint("openrouter").capabilities.streaming
    assert not config.endpoint("openrouter").capabilities.batch
    assert config.endpoint("openrouter-batch").capabilities.batch


def test_shipped_template_loads_as_empty_config(tmp_path):
    assert load_providers(write(tmp_path, PROVIDERS_TEMPLATE)).providers == {}


def test_missing_file_points_at_init(tmp_path):
    with pytest.raises(ConfigError, match="snug init"):
        load_providers(tmp_path / "nope.yaml")


def test_unknown_kind_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="invalid"):
        load_providers(write(tmp_path, "providers:\n  x: {kind: carrier-pigeon}\n"))


def test_unknown_endpoint_and_model(tmp_path):
    config = load_providers(write(tmp_path, SAMPLE))
    with pytest.raises(ConfigError, match="unknown provider"):
        config.endpoint("nope")
    with pytest.raises(ConfigError, match="not listed"):
        config.check_model("openrouter", "other/model")


def test_api_key_comes_from_environment_and_is_not_in_the_error(tmp_path):
    endpoint = load_providers(write(tmp_path, SAMPLE)).endpoint("openrouter")
    assert endpoint.api_key({"OPENROUTER_API_KEY": "sk-test"}) == "sk-test"
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY is not set"):
        endpoint.api_key({})
