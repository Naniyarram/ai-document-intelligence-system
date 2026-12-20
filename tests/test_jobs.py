from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import jobs


@pytest.mark.parametrize(
    "name,data",
    [("../a.txt", b"x"), ("a.png", b"x"), ("a.xlsx", b"bad"), ("a.txt", b"")],
)
def test_unsafe(name, data):
    with pytest.raises(ValueError):
        jobs.validate_file(name, data)


def test_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMA_HOST", "test")
    monkeypatch.setattr(jobs.redis, "lock", lambda *a, **kw: nullcontext())
    send = Mock()
    monkeypatch.setattr(jobs.ingest, "apply_async", send)
    client = TestClient(app)

    def upload():
        return client.post(
            "/api/v1/documents/upload", files={"file": ("a.txt", b"hello")}
        )

    response = upload()
    assert response.status_code == 202 and response.json() == upload().json()
    assert send.call_count == 1
    url = "/api/v1/jobs/" + response.json()["id"]
    assert client.get(url).json()["state"] == "queued"
    assert client.get(url, headers={"X-Workspace": "another"}).status_code == 404


def test_worker_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_DIR", str(tmp_path))
    monkeypatch.setattr(jobs.redis, "lock", lambda *a, **kw: nullcontext())
    job, _ = jobs.register("one", "test.txt", b"    ")
    jobs.ingest.run(jobs.root("one").name, job["id"])
    assert jobs.versions("one")[0]["state"] == "failed"
