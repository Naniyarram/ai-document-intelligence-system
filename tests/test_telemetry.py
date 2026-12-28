import pytest
from src.telemetry import record, summary, timed, directory


def test_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_DIR", str(tmp_path))
    monkeypatch.setenv("PRICES_PER_MILLION", '{"test/model":[1,2]}')
    for i in range(1, 101):
        record(
            "provider",
            i,
            "ok",
            model="model",
            provider="test",
            prompt_tokens=10,
            completion_tokens=5,
            prompt="private",
            api_key="private",
        )
    row = summary()[0]
    assert (row["p50_ms"], row["p95_ms"]) == (50, 95)
    assert row["estimated_usd"] == pytest.approx(0.002)
    assert "private" not in next(directory().glob("*.jsonl")).read_text()


def test_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        timed("worker")(int)("abc")
    assert summary()[0]["failures"] == 1
