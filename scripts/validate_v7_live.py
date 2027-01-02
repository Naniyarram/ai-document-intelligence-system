"""One instrumented validation of the corrected V7 overlay. Defaults to local checks only."""

import argparse
import getpass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
import warnings

RUNNER_HASH = "446a6ad42ca4f1d1f17ba1448dd3e245eec1a20c56fc9202483811e4972c203d"
BASE = "https://api.groq.com/openai/v1"
COMPLETE = "CHECK COMPLETE instrumented V7"
COMPARISON_COMPLETE = "CHECK COMPLETE V7 comparison only"
CASES = ("scan", "chart", "comparison", "structured-summary", "skills", "education",
         "work-experience", "notes", "research", "unsupported", "markdown",
         "scanned-total", "dashboard-color", "dashboard-table")
# The final batch uploads both visual files before the Markdown question.
VISUALS_BEFORE = {"scan": ("scan",), "chart": ("chart",), "markdown": ("scanned-total", "dashboard")}
PLAN = []
for case in CASES:
    PLAN.extend((name, "Visual") for name in VISUALS_BEFORE.get(case, ()))
    PLAN.extend(((case, "Draft"), (case, "Verdict")))
MAX_CALLS = 32
COMPARISON_PLAN = (("comparison", "Draft"), ("comparison", "Verdict"))


def require(ok, message):
    if not ok:
        raise SystemExit("STOP " + message)


def error_details(response, schema):
    """Only return known schema names and structural errors, never response text."""
    from src.providers import error_code
    from src.generation.model_pair import decode_output, OutputError

    try:
        error = response.json()["error"]
    except (ValueError, TypeError, KeyError, RecursionError):
        return {"error_object": False}
    if not isinstance(error, dict):
        return {"error_object": False}
    details = {"code": error_code(response)}
    for field, allowed in [
        ("type", ("invalid_request_error", "server_error", "validation_error", "api_error")),
        ("param", ("response_format", "response_format.json_schema", "response_format.json_schema.schema",
                   "messages", "model", "reasoning_effort")),
    ]:
        if error.get(field) in allowed:
            details[field] = error[field]
    message = error.get("message")
    if isinstance(message, str):
        details["message_chars"] = len(message)
        markers = ("invalid schema", "unsupported", "failed to generate json", "failed to validate",
                   "json_schema", "response_format", "failed_generation", "strict", "required",
                   "additional properties", "boolean", "unexpected end", "truncated",
                   "unexpected token", "invalid character", "expected object", "missing property",
                   "empty response", "maximum context length", "max_completion_tokens", *schema.model_fields)
        details["markers"] = [word for word in markers if word in message.lower()]
    raw = error.get("failed_generation")
    details["failed_generation_present"] = raw is not None
    if "failed_generation" not in error:
        details["generation_state"] = "missing"
    elif raw is None:
        details["generation_state"] = "null"
    elif not isinstance(raw, str):
        details["generation_state"] = "non_string"
    else:
        details["characters"] = len(raw)
        # An empty error field tells us nothing about the model's output syntax.
        if not raw.strip():
            details["generation_state"] = "whitespace" if raw else "empty"
            return details
        details["generation_state"] = "text"
        try:
            decode_output(raw, schema)
        except OutputError as exc:
            details.update(local_error=exc.kind, field=exc.field)
        else:
            details["local_shape_only"] = "valid"
    return details


def review_input(body):
    """Describe the synthetic comparison before a successful review receipt exists."""
    from src.generation.evidence import REVIEW_COMPARISON_RULES

    try:
        system, user = body["messages"]
        context = json.loads(user["content"])
        proposal = context["proposal"]
        passages = context["passages"]
        return {
            "supported": proposal["status"] == "supported",
            "comparison_rules": REVIEW_COMPARISON_RULES in system["content"],
            "documents": len({p["document"] for p in passages}),
            "citations": len(proposal["citations"]),
            "excerpts_per_passage": [len(p.get("cited_excerpts", [])) for p in passages],
            "system_sha256": hashlib.sha256(system["content"].encode()).hexdigest(),
        }
    except (KeyError, ValueError, TypeError, AttributeError, RecursionError):
        return {"unavailable": True}


class Audit:
    """Observe the existing HTTP calls in this isolated process. Never resend a request."""

    def __init__(self, comparison_only=False):
        self.catalog = self.calls = 0
        self.plan = COMPARISON_PLAN if comparison_only else PLAN
        require(len(self.plan) == (2 if comparison_only else MAX_CALLS), "Unexpected suite size.")

    def observe(self, request, send):
        from src.generation.evidence import Visual, Draft, Verdict, VERDICT_FORMAT
        from src.generation.model_pair import GROQ, GROQ_VISION, structured_output

        if request.method == "GET":
            require(str(request.url) == BASE + "/models" and not self.catalog, "Unexpected catalog request.")
            self.catalog = 1
            response = send()
            print("AUDIT catalog HTTP", response.status_code, flush=True)
            return response
        require(request.method == "POST" and str(request.url) == BASE + "/chat/completions"
                and self.catalog and self.calls < len(self.plan), "Unexpected request or call budget exceeded.")
        body = json.loads(request.content)
        fmt = body["response_format"]
        case, stage = self.plan[self.calls]
        schema = {"Visual": Visual, "Draft": Draft, "Verdict": Verdict}[stage]
        if schema is Visual:
            require(body["model"] == GROQ_VISION and fmt == {"type": "json_object"},
                    f"{case}: expected the Qwen visual request.")
        else:
            require(body["model"] == GROQ, "Unexpected text model.")
            if schema is Verdict and fmt.get("json_schema", {}).get("name") == "Draft":
                raise SystemExit(f"STOP {case}: rejected draft. Second draft blocked before transmission.")
            require(fmt == {"type": "json_schema", "json_schema": structured_output(schema)},
                    f"{case}: expected strict {stage} schema.")
            if schema is Verdict:
                require(VERDICT_FORMAT in body["messages"][0]["content"], "Missing corrected review format.")

        self.calls += 1
        label = f"{self.calls} {case} {schema.__name__}"
        print("AUDIT sending", label, flush=True)
        response = send()
        if response.status_code != 200:
            info = error_details(response, schema)
            if case == "comparison" and schema is Verdict:
                info["review_input"] = review_input(body)
            info.update(http=response.status_code, request_bytes=len(request.content),
                        request_sha256=hashlib.sha256(request.content).hexdigest())
            rid = response.headers.get("x-request-id", "")
            if re.fullmatch(r"req_[a-zA-Z0-9_-]{12,90}", rid):
                info["request_id"] = rid
            print("AUDIT rejected", label, json.dumps(info, sort_keys=True), flush=True)
        return response


def suite(comparison_only=False):
    import httpx
    from scripts.check_intelligence import catalog, run
    from scripts.check_user_documents import structured_resume, journey, resources
    from src.generation.model_pair import InferenceError
    from src.ingestion.guarded import InvalidUpload

    require(__debug__ and os.getenv("SESSION_AI") == "1", "Expected the intelligence image with assertions enabled.")
    key = sys.stdin.readline().strip()
    require(key, "Missing Groq credential.")
    os.environ["GROQ_API_KEY"] = key
    audit = Audit(comparison_only)
    original = httpx.Client.send

    def observed(client, request, **kwargs):
        kwargs["follow_redirects"] = False
        return audit.observe(request, lambda: original(client, request, **kwargs))

    httpx.Client.send = observed
    try:
        if comparison_only:
            catalog()
            run(live=True, comparison_only=True)
        else:
            run(live=True)
            structured_resume(resources, live=True)
            journey(resources, live=True)
        require(audit.catalog == 1 and audit.calls == len(audit.plan),
                "Missing live operations.")
    except (InferenceError, InvalidUpload) as exc:
        raise SystemExit("STOP " + str(exc)) from None
    finally:
        httpx.Client.send = original
        print("AUDIT total inference requests", audit.calls, flush=True)
    print(COMPARISON_COMPLETE if comparison_only else COMPLETE, flush=True)


def windows(live, comparison_only=False):
    script = Path(__file__).resolve()
    path = script.with_name("verify_retrieval.py")
    require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == RUNNER_HASH,
            "Place this script beside the corrected docai-v7-verdict verify_retrieval.py.")
    spec = importlib.util.spec_from_file_location("retrieval", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.launch_command()
    flags = runner.mounts()
    print("Verified the corrected V7 files and local image.")
    if not live:
        print("Preflight only. No provider requests.")
        print("Use --comparison to validate only the two synthetic invoices after approval.")
        print(f'For one live run, use: py -3.11 -B ".\\{script.name}" --live')
        print("Type LIVE at the confirmation prompt. Provider charges may apply.")
        return
    count = len(COMPARISON_PLAN) if comparison_only else MAX_CALLS
    confirmation = "COMPARE" if comparison_only else "LIVE"
    expected = COMPARISON_COMPLETE if comparison_only else COMPLETE
    print(f"One synthetic run. One catalog lookup and up to {count} inference calls. No retries. Quota or charges may apply.")
    require(input(f"Type {confirmation} to approve one run: ").strip() == confirmation, "Cancelled without inference.")
    key = os.environ.pop("GROQ_API_KEY", "").strip()
    if not key:
        require(sys.stdin.isatty(), "Use an interactive PowerShell window.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("GROQ_API_KEY (hidden): ").strip()
    require(key and key.isascii() and key.isprintable() and " " not in key, "Invalid credential format.")
    args = ["docker", "run", "--rm", "--pull=never", "-i", "--cpus=1", "--memory=2g",
            "--memory-swap=2g", "--pids-limit=256", *flags,
            "--mount", f"type=bind,source={script},target=/app/scripts/validate_v7_live.py,readonly",
            runner.IMAGE, "python", "-B", "-u", "-m", "scripts.validate_v7_live", "--inside"]
    args.append("--comparison" if comparison_only else "--live")
    done = False
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        with proc.stdin as stream:
            stream.write((key + "\n").encode("ascii"))
        for raw in proc.stdout:
            line = raw.decode(errors="replace").strip()
            if line.startswith(("AUDIT ", "STOP ", "CHECK ", "Hybrid retrieval")):
                print(line.replace(key, "[hidden]"), flush=True)
            done |= line == expected
        status = proc.wait()
    require(done and status == 0, f"Live validation incomplete (exit {status}). Do not automatically retry.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true",
                      help="After preflight, prompt for LIVE to run the synthetic Groq suite once.")
    mode.add_argument("--comparison", action="store_true",
                      help="Prompt for COMPARE to run only the two-invoice case with a two-call cap.")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    try:
        if options.inside:
            require(options.live or options.comparison, "Missing explicit validation mode.")
            suite(options.comparison)
        else:
            windows(options.live or options.comparison, options.comparison)
    except Exception as exc:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        raise SystemExit(f"STOP {type(exc).__name__} at {Path(frame.filename).name} line {frame.lineno}") from None
