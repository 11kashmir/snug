from fastapi.testclient import TestClient

from snug.config import Settings
from snug.web.app import create_app

PROVIDERS = """\
providers:
  mock:
    kind: mock
    models: [m]
    api_key_env: SECRET_KEY_NAME
    headers: {X-Token: hush}
    capabilities: {streaming: true}
"""


def client_for(tmp_path):
    (tmp_path / "providers.yaml").write_text(PROVIDERS)
    return TestClient(create_app(Settings(data_dir=tmp_path, providers_path=None)))


def test_providers_lists_endpoints_without_secrets(tmp_path):
    with client_for(tmp_path) as client:
        response = client.get("/api/providers")

    [provider] = response.json()
    assert (provider["name"], provider["models"]) == ("mock", ["m"])
    assert provider["capabilities"]["streaming"] is True
    assert "SECRET_KEY_NAME" not in response.text and "hush" not in response.text


def test_usage_totals_add_up_across_requests(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_KEY_NAME", "x")
    body = {"provider": "mock", "model": "m", "messages": [{"role": "user", "content": "hi"}]}
    with client_for(tmp_path) as client:
        assert client.get("/api/usage").json() == []
        client.post("/api/requests/live", json=body)
        client.post("/api/requests/live", json=body)
        [row] = client.get("/api/usage").json()

    assert (row["provider"], row["mode"], row["purpose"]) == ("mock", "live", "test")
    assert (row["calls"], row["errors"]) == (2, 0)
    assert (row["input_tokens"], row["output_tokens"]) == (2, 8)
