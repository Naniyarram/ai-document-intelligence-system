import json
import math
import os
import time
from collections import defaultdict, deque
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from uuid import uuid4

trace = ContextVar("trace", default=None)
job_id = ContextVar("job_id", default=None)


def directory():
    return Path(os.getenv("STORE_DIR", "data/store")) / "metrics"


def cost(event):
    try:
        key = f"{event['provider']}/{event['model']}"
        rates = json.loads(os.getenv("PRICES_PER_MILLION", "{}"))[key]
        total = (
            event["prompt_tokens"] * rates[0] + event["completion_tokens"] * rates[1]
        ) / 1e6
        return total if math.isfinite(total) and total >= 0 else None
    except (LookupError, ValueError, TypeError, OverflowError):
        return None


def record(stage, latency_ms, outcome, **attributes):
    allowed = {"provider", "model", "prompt_tokens", "completion_tokens", "attempt"}
    event = {key: value for key, value in attributes.items() if key in allowed}
    event.update(
        time=time.time(),
        stage=stage,
        latency_ms=round(latency_ms, 2),
        outcome=outcome,
        trace=trace.get() or uuid4().hex,
        job=job_id.get(),
        cost_usd=cost(event),
    )
    try:
        folder = directory()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{os.uname().nodename}-{os.getpid()}.jsonl"
        if path.exists() and path.stat().st_size > 5_000_000:
            path.replace(path.with_suffix(".prev"))
        with path.open("a") as stream:
            stream.write(json.dumps(event) + "\n")
    except OSError:
        pass


def timed(stage):
    def decorate(fn):
        @wraps(fn)
        def measured(*args, **kwargs):
            token = trace.set(trace.get() or uuid4().hex)
            start = time.perf_counter()
            outcome = "error"
            try:
                result = fn(*args, **kwargs)
                outcome = "ok"
                return result
            finally:
                record(stage, (time.perf_counter() - start) * 1000, outcome)
                trace.reset(token)

        return measured

    return decorate


def summary():
    groups = defaultdict(list)
    for file in directory().glob("*.jsonl"):
        with file.open() as stream:
            for line in deque(stream, maxlen=2000):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                groups[(event["stage"], event.get("model"))].append(event)
    rows = []
    for (stage, model), events in groups.items():
        times = sorted(e["latency_ms"] for e in events)
        costs = [e["cost_usd"] for e in events if e["cost_usd"] is not None]
        rows.append(
            dict(
                stage=stage,
                model=model,
                count=len(events),
                p50_ms=times[math.ceil(0.5 * len(times)) - 1],
                p95_ms=times[math.ceil(0.95 * len(times)) - 1],
                failures=sum(e["outcome"] != "ok" for e in events),
                limited=sum(e["outcome"] == "rate_limit" for e in events),
                input_tokens=sum(e.get("prompt_tokens", 0) for e in events),
                output_tokens=sum(e.get("completion_tokens", 0) for e in events),
                priced_calls=len(costs),
                estimated_usd=sum(costs) if costs else None,
            )
        )
    return rows
