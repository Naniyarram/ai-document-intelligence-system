"""Exercise a running Compose stack with the public sample."""

import time
from pathlib import Path
from uuid import uuid4

import httpx


def smoke():
    with httpx.Client(
        base_url="http://127.0.0.1:8080",
        timeout=30,
        headers={"X-Workspace": uuid4().hex},
    ) as client:
        for _ in range(90):
            try:
                if (
                    client.get("/ready").is_success
                    and httpx.get("http://127.0.0.1:8501/_stcore/health").text.strip()
                    == "ok"
                ):
                    break
            except httpx.TransportError:
                pass
            time.sleep(2)
        else:
            raise RuntimeError("Services failed readiness")
        path = Path("data/sample_consulting_agreement.txt")
        files = {"file": (path.name, path.read_bytes())}
        upload = "/api/v1/documents/upload"
        job = client.post(upload, files=files).raise_for_status().json()
        assert client.post(upload, files=files).json()["id"] == job["id"]
        for _ in range(90):
            state = client.get("/api/v1/jobs/" + job["id"]).raise_for_status().json()
            if state["state"] in {"completed", "failed"}:
                break
            time.sleep(2)
        assert state["state"] == "completed", state["state"]
        assert state["summary"]["indexed_chunks"] == 14
        query = {"document_name": path.name, "question": "What is the fixed fee?"}
        response = client.post("/api/v1/query", json=query).raise_for_status()
        assert "84,200" in response.json()["answer"]
        assert response.headers["X-Request-ID"] and response.json()["sources"]
        assert (
            client.get(
                "/api/v1/documents", headers={"X-Workspace": uuid4().hex}
            ).json()["documents"]
            == []
        )
        print(
            "Ready, duplicate detection, indexing, query, citations and workspace isolation passed."
        )


if __name__ == "__main__":
    smoke()
