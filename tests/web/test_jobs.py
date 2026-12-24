from fastapi.testclient import TestClient

from snug.config import Settings
from snug.web.app import create_app

PROVIDERS = """\
providers:
  mock-batch:
    kind: mock
    models: [m]
    capabilities: {batch: true}
  mock-live:
    kind: mock
    models: [m]
    capabilities: {streaming: true}
"""

BODY = {"provider": "mock-batch", "model": "m", "messages": [{"role": "user", "content": "hi"}]}


def client_for(tmp_path):
    (tmp_path / "providers.yaml").write_text(PROVIDERS)
    return TestClient(create_app(Settings(data_dir=tmp_path, providers_path=None)))


def test_queue_flush_inspect_and_cancel(tmp_path):
    with client_for(tmp_path) as client:
        queued = client.post("/api/requests/batch", json=BODY)
        assert queued.status_code == 202
        job_id = queued.json()["id"]

        assert client.post("/api/jobs/flush").json() == {"still_queued": 0}
        assert client.get(f"/api/jobs/{job_id}").json()["state"] == "submitted"
        assert [j["id"] for j in client.get("/api/jobs?state=submitted").json()] == [job_id]

        assert client.post(f"/api/jobs/{job_id}/cancel").json()["state"] == "cancelled"
        assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 409
        assert client.get("/api/jobs/nope").status_code == 404
        assert client.post("/api/jobs/nope/cancel").status_code == 404


def test_live_only_endpoint_cannot_be_queued(tmp_path):
    with client_for(tmp_path) as client:
        response = client.post("/api/requests/batch", json=BODY | {"provider": "mock-live"})
    assert response.status_code == 400
