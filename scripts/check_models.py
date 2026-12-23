"""Run one synthetic probe using the configured provider without local fallback."""

import argparse
import json
import time
from pathlib import Path

from pydantic import BaseModel

from scripts.benchmark import visual
from src.providers import ProviderError, describe, provider, usage


class Invoice(BaseModel):
    identifier: str
    total: int


def check(task):
    vision = task == "chart"
    client = provider(vision)
    report = {
        "fixture": task + "-v1",
        "provider": client.name,
        "model": client.model,
        "correct": None,
        "outcome": "ok",
    }
    usage.clear()
    started = time.perf_counter()
    try:
        if vision:
            result, _ = describe(
                visual("West sales 83 units", True),
                "png",
                "How many units are shown? Return only the integer.",
            )
            report["correct"] = result.strip() == "83"
        else:
            prompt = "Extract the identifier and total from this synthetic invoice. Identifier EX-123. Total 42."
            if task == "json":
                result = client.complete(
                    [{"role": "user", "content": prompt + " Return JSON."}], Invoice
                )
                report["correct"] = result == Invoice(identifier="EX-123", total=42)
            else:
                result = client.complete(
                    [
                        {
                            "role": "user",
                            "content": prompt + " Reply with just the two values.",
                        }
                    ]
                )
                report["correct"] = "EX-123" in result and "42" in result
    except ProviderError as error:
        report["outcome"] = str(error)
    report["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
    report["attempts"] = list(usage)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["text", "json", "chart"])
    report = check(parser.parse_args().task)
    destination = Path(f"artifacts/evaluation/provider-{time.time_ns()}.json")
    with destination.open("x") as file:
        json.dump(report, file, indent=2)
    print(destination, report["outcome"], "correct", report["correct"])
    raise SystemExit(0 if report["correct"] else 1)
