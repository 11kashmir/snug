import sqlite3

from fastapi.testclient import TestClient

from snug.config import Settings
from snug.web.app import create_app

PROVIDERS = """\
providers:
  mock:
    kind: mock
    models: [m]
    capabilities: {streaming: true}
"""

BODY = {"provider": "mock", "model": "m", "messages": [{"role": "user", "content": "hi"}]}


def client_for(tmp_path):
    (tmp_path / "providers.yaml").write_text(PROVIDERS)
    return TestClient(create_app(Settings(data_dir=tmp_path, providers_path=None)))


def test_live_request_streams_events_and_logs(tmp_path):
    with client_for(tmp_path) as client:
        response = client.post("/api/requests/live", json=BODY)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.count("event: text") == 4
    assert "event: done" in response.text and '"output_tokens":4' in response.text
    with sqlite3.connect(tmp_path / "snug.db") as conn:
        assert conn.execute("SELECT status FROM request_log").fetchall() == [("stop",)]


def test_unknown_endpoint_is_a_400(tmp_path):
    with client_for(tmp_path) as client:
        response = client.post("/api/requests/live", json=BODY | {"provider": "nope"})
    assert response.status_code == 400
    assert "nope" in response.json()["detail"]
