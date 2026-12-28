"""Fixed models for anonymous staging. No model substitution, retries or local completions."""

import base64
import json
import os
import time
from collections import deque
from threading import Lock

from pydantic import ValidationError

from config import _get_int
from src.providers import Groq, GROQ_VISION, ProviderError

GROQ = "openai/gpt-oss-120b"
GROQ_URL = "https://api.groq.com/openai/v1"
calls = deque()
lock = Lock()


class InferenceError(Exception):
    """Safe to show. Never interpolate provider text, request data or exception details."""


def client_for(model):
    if model not in (GROQ, GROQ_VISION):
        raise InferenceError("Unknown model")
    timeout = (
        min(_get_int("VISION_TIMEOUT", 65), 100)
        if model == GROQ_VISION
        else min(_get_int("TEXT_TIMEOUT", 45), 90)
    )
    return Groq(
        "groq", GROQ_URL, model, os.getenv("GROQ_API_KEY", "").strip(), timeout, True
    )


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
    if (image is not None) != (model == GROQ_VISION):
        raise InferenceError("Use Qwen for images and GPT-OSS for text.")
    if image is not None and (
        not isinstance(image, bytes)
        or not image.startswith(b"\xff\xd8")
        or not image.endswith(b"\xff\xd9")
        or len(image) > 3 * 1024 * 1024
    ):
        raise InferenceError("Invalid JPEG preview.")
    limit()
    system = (
        instruction
        + "\nReturn a single JSON object without markdown matching "
        + json.dumps(schema.model_json_schema())
    )
    content = json.dumps(payload, ensure_ascii=False)
    if image is not None:
        url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
        parts = [
            dict(type="text", text=system + "\n" + content),
            dict(type="image_url", image_url=dict(url=url)),
        ]
        messages = [dict(role="user", content=parts)]
    else:
        messages = [dict(role="system", content=system), dict(role="user", content=content)]
    receipt = {}
    try:
        raw = client.complete(
            messages,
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
        if exc.status in (429, 503):
            details += ". Please retry later. No result was accepted."
        raise InferenceError(details) from None
    except ValidationError:
        raise InferenceError(
            f"{client.name} {model}: HTTP 200 invalid {schema.__name__} JSON"
        ) from None
    receipt.update(validated=True, schema=schema.__name__)
    receipts.append(receipt)
    return obj
