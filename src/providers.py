"""Provider-specific payloads and a common, bounded HTTP transport."""

from src.telemetry import record
import base64
import os
import random
import time
from collections import deque
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel, ValidationError

from config import Config, _get_bool, _get_int

GROQ_VISION = "qwen/qwen3.8-27b"
usage = deque(maxlen=1000)


class ProviderError(Exception):
    """Only bounded, non-sensitive failure metadata may cross the UI boundary."""

    def __init__(self, reason, *, status=None, code=None):
        super().__init__(reason)
        self.status = status
        self.code = code


def error_code(response):
    try:
        value = response.json()["error"]["code"]
    except (KeyError, TypeError, ValueError):
        return None
    if isinstance(value, int):
        return value
    if value in (
        "invalid_api_key",
        "rate_limit_exceeded",
        "model_not_found",
        "json_validate_failed",
        "model_decommissioned",
        "invalid_request_error",
        "context_length_exceeded",
        "insufficient_quota",
        "invalid_model",
    ):
        return value
    return None


@dataclass
class Provider:
    name: str
    url: str
    model: str
    key: str = field(repr=False)
    timeout: int
    enabled: bool

    def payload(self, messages, schema):
        if schema:
            raise ProviderError("schema_unsupported")
        return {"model": self.model, "messages": messages, "max_tokens": 2048}

    def complete(
        self,
        messages: list,
        schema: type[BaseModel] | None = None,
        *,
        verify_identity=False,
        output_schema=None,
        receipt=None,
    ):
        if not self.enabled or not self.key:
            raise ProviderError("disabled" if not self.enabled else "missing_key")
        body = self.payload(messages, schema)
        retries = min(4, _get_int("PROVIDER_RETRIES", 2, minimum=0))
        if verify_identity:
            retries = 0
            if self.name == "groq":
                if output_schema is not None:
                    body["response_format"] = {"type": "json_schema", "json_schema": output_schema}
                else:
                    body["response_format"] = {"type": "json_object"}
                body["reasoning_effort"] = "none" if self.model == GROQ_VISION else "low"
                body["temperature"] = 0
        for attempt in range(retries + 1):
            status = code = None
            reason = "invalid_response"
            started = time.monotonic()
            event = dict(
                provider=self.name,
                model=self.model,
                attempt=attempt,
                outcome="invalid_response",
            )
            try:
                response = httpx.post(
                    self.url + "/chat/completions",
                    json=body,
                    timeout=self.timeout,
                    headers={"Authorization": f"Bearer {self.key}"},
                )
                status = response.status_code
                if status == 200:
                    data = response.json()
                    if data.get("error"):
                        reason = "provider_error"
                        code = error_code(response)
                        raise ValueError()
                    if verify_identity:
                        actual = data.get("model")
                        allowed = {self.model}
                        # OpenRouter can return the canonical model without its routing suffix.
                        if self.name == "openrouter":
                            allowed.add(self.model.removesuffix(":free"))
                        if actual not in allowed:
                            reason = "unexpected_model"
                            raise ValueError()
                        finish = data["choices"][0].get("finish_reason")
                        if finish != "stop":
                            reason = "token_limit" if finish == "length" else "incomplete_response"
                            raise ValueError()
                    tokens = data.get("usage") or {}
                    for key in ("prompt_tokens", "completion_tokens"):
                        if isinstance(tokens.get(key), int):
                            event[key] = tokens[key]
                    message = data["choices"][0]["message"]
                    if message.get("refusal"):
                        reason = "refusal"
                        raise ValueError()
                    content = message["content"].strip()
                    if not content:
                        raise ValueError()
                    result = schema.model_validate_json(content) if schema else content
                    if receipt is not None:
                        receipt.update(
                            provider=self.name,
                            requested=self.model,
                            returned=data.get("model"),
                            http=status,
                            validated=bool(schema),
                            finish="stop" if verify_identity else None,
                            **{k: event[k] for k in ("prompt_tokens", "completion_tokens") if k in event},
                        )
                    event["outcome"] = "ok"
                    return result
                code = error_code(response)
                reason = {
                    401: "auth",
                    403: "auth",
                    402: "quota",
                    429: "rate_limit",
                    408: "timeout",
                }.get(status, "server" if status >= 500 else "request")
                if status == 429 and "quota" in response.text.lower():
                    reason = "quota"
            except httpx.TimeoutException:
                reason = "timeout"
            except httpx.TransportError:
                reason = "transport"
            except (
                ValidationError,
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                IndexError,
            ):
                pass
            finally:
                event["latency_ms"] = round(1000 * (time.monotonic() - started), 2)
                if event["outcome"] != "ok":
                    event["outcome"] = reason
                usage.append(event)
                record("provider", **event)
            if (
                reason not in {"rate_limit", "server", "transport", "timeout"}
                or attempt == retries
            ):
                raise ProviderError(reason, status=status, code=code)
            time.sleep(2**attempt + random.random())


class Groq(Provider):
    def payload(self, messages, schema):
        if self.model == GROQ_VISION:
            if schema is not None:
                raise ProviderError("unexpected_schema_mode")
            parts = messages[0].get("content") if len(messages) == 1 else None
            if not (
                isinstance(parts, list)
                and messages[0].get("role") == "user"
                and len(parts) == 2
                and parts[0].get("type") == "text"
                and parts[1].get("type") == "image_url"
                and parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
            ):
                raise ProviderError("one_image_required")
            return dict(model=self.model, messages=messages, max_completion_tokens=2048)
        if any(not isinstance(m["content"], str) for m in messages):
            raise ProviderError("text_only")
        body = dict(model=self.model, messages=messages, max_completion_tokens=4096)
        if schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                    "strict": False,
                },
            }
        return body


class OpenRouter(Provider):
    def payload(self, messages, schema):
        return {
            **super().payload(messages, schema),
            "provider": {"allow_fallbacks": False},
        }


def provider(vision=False):
    name = os.getenv(
        "VISION_PROVIDER" if vision else "TEXT_PROVIDER",
        "openrouter" if vision else "groq",
    ).lower()
    enabled = _get_bool(
        "ALLOW_EXTERNAL_VISION" if vision else "ALLOW_EXTERNAL_TEXT", False
    )
    timeout = _get_int(
        "VISION_TIMEOUT" if vision else "TEXT_TIMEOUT", 90 if vision else 60
    )
    override = Config.VLM_MODEL if vision else Config.LLM_MODEL
    if name == "groq" and not vision:
        return Groq(
            name,
            "https://api.groq.com/openai/v1",
            override or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            os.getenv("GROQ_API_KEY", ""),
            timeout,
            enabled,
        )
    if name == "openrouter":
        model = os.getenv(
            "OPENROUTER_VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free"
        )
        return OpenRouter(
            name,
            "https://openrouter.ai/api/v1",
            override or (model if vision else Config.DEFAULT_OR_LLM),
            Config.OPENROUTER_API_KEY,
            timeout,
            enabled,
        )
    if name == "huggingface":
        return Provider(
            name,
            "https://router.huggingface.co/v1",
            override or (Config.DEFAULT_HF_VLM if vision else Config.DEFAULT_HF_LLM),
            Config.HF_TOKEN or Config.HF_API_KEY,
            timeout,
            enabled,
        )
    raise ProviderError("unsupported_provider")


def describe(image: bytes, fmt: str, prompt: str):
    client = provider(True)
    url = f"data:image/{fmt};base64," + base64.b64encode(image).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": prompt},
    ]
    return client.complete([{"role": "user", "content": content}]), client.model
