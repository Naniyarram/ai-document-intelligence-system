"""Fixed models for anonymous staging. No model substitution, retries or local completions."""

import base64
import json
import os
import time
from collections import deque
from threading import Lock

import httpx
from pydantic import ValidationError

from config import _get_int
from src.providers import Groq, OpenRouter, ProviderError

GROQ = "openai/gpt-oss-120b"
NVIDIA = "nvidia/nemotron-3.5-super-vl:free"
calls = deque()
lock = Lock()
catalog_until = 0.0


class InferenceError(Exception):
    """Safe to show. Never interpolate provider text, request data or exception details."""


def client_for(model):
    if model == GROQ:
        return Groq(
            "groq",
            "https://api.groq.com/openai/v1",
            model,
            os.getenv("GROQ_API_KEY", "").strip(),
            min(_get_int("TEXT_TIMEOUT", 45), 90),
            True,
        )
    if model == NVIDIA:
        return OpenRouter(
            "openrouter",
            "https://openrouter.ai/api/v1",
            model,
            os.getenv("OPENROUTER_API_KEY", "").strip(),
            min(_get_int("VISION_TIMEOUT", 65), 100),
            True,
        )
    raise InferenceError("Unknown model")


def require_vision():
    global catalog_until
    if time.monotonic() < catalog_until:
        return
    try:
        response = httpx.get(client_for(NVIDIA).url + "/models", timeout=12)
        if response.status_code != 200:
            raise InferenceError(f"openrouter: catalog HTTP {response.status_code}")
        entry = next((m for m in response.json()["data"] if m["id"] == NVIDIA), None)
        if not entry:
            raise InferenceError(f"openrouter: {NVIDIA} absent from model catalog")
        if not {"image", "text"}.issubset(entry["architecture"]["input_modalities"]):
            raise InferenceError(
                f"openrouter: {NVIDIA} lacks advertised image and text input"
            )
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise InferenceError(
            "openrouter: catalog check failed (" + type(exc).__name__ + ")"
        ) from None
    catalog_until = time.monotonic() + 600


def limit():
    with lock:
        now = time.monotonic()
        while calls and now - calls[0] >= 60:
            calls.popleft()
        if len(calls) >= min(60, _get_int("MODEL_CALLS_PER_MINUTE", 12)):
            raise InferenceError("Demo request limit reached. Retry in one minute.")
        calls.append(now)


def ask_model(model, instruction, payload, schema, receipts, image=None):
    client = client_for(model)
    if not client.key:
        raise InferenceError(client.name + ": missing credential")
    if image is not None and model != NVIDIA:
        raise InferenceError("Image input requires the vision model")
    if model == NVIDIA:
        require_vision()
    limit()
    system = (
        instruction
        + "\nReturn a single JSON object without markdown matching "
        + json.dumps(schema.model_json_schema())
    )
    content = json.dumps(payload, ensure_ascii=False)
    if image is not None:
        url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
        content = [
            dict(type="text", text=content),
            dict(type="image_url", image_url=dict(url=url)),
        ]
    receipt = {}
    try:
        raw = client.complete(
            [dict(role="system", content=system), dict(role="user", content=content)],
            verify_identity=True,
            receipt=receipt,
        )
        obj = schema.model_validate_json(raw)
    except ProviderError as exc:
        details = f"{client.name} {model}: {exc}"
        if exc.status:
            details += f" HTTP {exc.status}"
        if exc.code is not None:
            details += f" code {exc.code}"
        raise InferenceError(details) from None
    except ValidationError:
        raise InferenceError(
            f"{client.name} {model}: HTTP 200 invalid {schema.__name__} JSON"
        ) from None
    receipt.update(validated=True, schema=schema.__name__)
    receipts.append(receipt)
    return obj
