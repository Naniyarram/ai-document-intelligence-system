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


class OutputError(InferenceError):
    """A completed model output that failed strict decoding. No provider data in errors."""

    def __init__(self, kind, field):
        self.kind = kind
        self.field = field
        super().__init__(f"Model output rejected ({kind}, {field}). No answer released.")


def structured_output(schema):
    """Constrain shape at Groq. Enforce all bounds and types again locally."""
    root = getattr(schema, "wire_model", schema).model_json_schema()

    def shape(node):
        if "$ref" in node:
            return shape(root["$defs"][node["$ref"].split("/")[-1]])
        if node["type"] == "object":
            fields = {key: shape(value) for key, value in node["properties"].items()}
            return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
        if node["type"] == "array":
            return dict(type="array", items=shape(node["items"]))
        return {k: node[k] for k in ("type", "enum") if k in node}

    return dict(name=schema.__name__, schema=shape(root), strict=True)


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise OutputError("duplicate key", "object")
        obj[key] = value
    return obj


def decode_output(raw, schema):
    try:
        data = json.loads(raw, object_pairs_hook=unique_keys)
        wire = getattr(schema, "wire_model", schema)
        parsed = wire.model_validate(data, strict=True)
        return parsed if wire is schema else schema.from_wire(parsed)
    except ValidationError as exc:
        issue = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        # Unknown keys can contain private text. Only expose known schema field names.
        location = issue["loc"]
        field = location[0] if location else None
        if wire is not schema and len(location) >= 3 and isinstance(location[1], int):
            field = location[2] if location[2] in schema.model_fields else "object"
        elif wire is schema:
            # Resolve only declared field names, never a model-supplied key.
            node = structured_output(schema)["schema"]
            path = []
            for key in location:
                if isinstance(key, int):
                    node = node.get("items", {})
                elif key in node.get("properties", {}):
                    path.append(key)
                    node = node["properties"][key]
                else:
                    path = []
                    break
            field = ".".join(path) or "object"
        elif field not in wire.model_fields:
            field = "object"
        raise OutputError(issue["type"], field) from None
    except (ValueError, RecursionError):
        raise OutputError("malformed JSON", "object") from None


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
        + json.dumps(getattr(schema, "wire_model", schema).model_json_schema())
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
            output_schema=structured_output(schema) if model == GROQ else None,
            receipt=receipt,
        )
        obj = decode_output(raw, schema)
    except ProviderError as exc:
        details = f"{client.name} {model}: {exc}"
        if exc.status:
            details += f" HTTP {exc.status}"
        if exc.code is not None:
            details += f" code {exc.code}"
        if exc.status in (429, 503):
            details += ". Please retry later. No result was accepted."
        raise InferenceError(details) from None
    except OutputError as exc:
        if model == GROQ:
            receipts.append(dict(receipt, schema=schema.__name__, validated=False,
                                 field=exc.field, reason=exc.kind, grounded=False))
        raise
    receipt.update(validated=True, schema=schema.__name__)
    receipts.append(receipt)
    return obj
