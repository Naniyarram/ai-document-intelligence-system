import httpx
import pytest
from pydantic import BaseModel

from src.providers import provider, ProviderError, usage
from src.generation.llm_handler import LLMHandler


class Item(BaseModel):
    amount: int


def test_offline(monkeypatch):
    monkeypatch.setenv("ALLOW_EXTERNAL_TEXT", "false")
    result = LLMHandler().answer(
        "invoice number?", [{"text": "Invoice number is INV-00420."}]
    )
    assert result["model"] == "local-fallback" and "INV-00420" in result["answer"]


@pytest.mark.parametrize(
    "status,reason,count",
    [
        (401, "auth", 1),
        (402, "quota", 1),
        (429, "rate_limit", 3),
        (503, "server", 3),
        (200, "invalid_response", 1),
    ],
)
def test_failure(monkeypatch, status, reason, count):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["json"]["model"])
        return httpx.Response(
            status, json={"choices": [{"message": {"content": "{}"}}]}
        )

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("time.sleep", lambda _: None)
    client = provider()
    client.enabled, client.key = True, "test"
    with pytest.raises(ProviderError, match=reason):
        client.complete([], Item)
    assert calls == [client.model] * count


def test_schema(monkeypatch):
    def post(url, **kwargs):
        assert kwargs["json"]["response_format"]["type"] == "json_schema"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"amount":4}'}}],
                "usage": {"prompt_tokens": 22},
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    client = provider()
    client.enabled, client.key = True, "test"
    assert client.complete([], Item).amount == 4
    assert usage[-1]["prompt_tokens"] == 22
    assert provider(True).name == "openrouter"


def test_visual_only_with_approval(monkeypatch):
    from src.providers import describe
    from src.ingestion.document_loader import DocumentPage
    from src.ingestion.vlm_handler import VLMHandler
    import src.providers as adapters

    monkeypatch.setattr(adapters.Config, "OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("ALLOW_EXTERNAL_VISION", "false")
    monkeypatch.setattr("shutil.which", lambda _: None)
    requests = []

    def post(url, **kw):
        requests.append(kw["json"])
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Scan 42"}}]}
        )

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(ProviderError, match="disabled"):
        describe(b"x", "png", "scan")
    assert not requests
    monkeypatch.setenv("ALLOW_EXTERNAL_VISION", "true")
    monkeypatch.setenv("VISION_PAGE_LIMIT", "1")
    pages = [DocumentPage("scan", n, text="text", image_bytes=b"x") for n in [0, 1]]
    VLMHandler().process_batch(pages)
    assert len(requests) == 1 and pages[1].text == "text"
    assert requests[0]["messages"][0]["content"][0]["type"] == "image_url"
    assert pages[0].text == "text\nScan 42"


def test_timeout(monkeypatch):
    def post(url, **kw):
        raise httpx.ReadTimeout("private")

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("PROVIDER_RETRIES", "0")
    client = provider()
    client.enabled, client.key = True, "test"
    with pytest.raises(ProviderError, match="^timeout$"):
        client.complete([])
    assert usage[-1]["outcome"] == "timeout"


def test_short_ocr_label(monkeypatch):
    monkeypatch.setenv("ALLOW_EXTERNAL_TEXT", "false")
    response = LLMHandler().answer(
        "West sales units",
        [
            {
                "text": "West sales 83 units",
                "metadata": {"source_file": "chart.png", "page_number": 0},
            }
        ],
    )
    assert "83" in response["answer"] and response["sources"][0]["file"] == "chart.png"


def test_probe_records_failure_without_scoring_it(monkeypatch):
    from scripts.check_models import check

    monkeypatch.setenv("ALLOW_EXTERNAL_TEXT", "false")
    report = check("json")
    assert report["outcome"] == "disabled"
    assert report["correct"] is None
    assert not report["attempts"]
