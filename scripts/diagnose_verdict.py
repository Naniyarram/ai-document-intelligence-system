"""Run alongside V7 validate_uploads.py. Only --once can contact Groq."""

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
import warnings

V7_SHA256 = "04ba23310a512c3122301013e4ccdb4ba64c3b0bba3a9f096694f0913f3ef1fe"
FIELDS = ("grounded", "addresses_question", "covers_documents")
URL = "https://api.groq.com/openai/v1/chat/completions"


def require(condition, message):
    if not condition:
        raise SystemExit("STOP " + message)


def report(label, data):
    print("AUDIT", label, json.dumps(data, ensure_ascii=True, sort_keys=True), flush=True)


def inspect_generation(raw):
    """Classify a rejected generation without disclosing any keys or values."""
    if raw is None:
        return {"present": False}
    result = {"present": True}
    if isinstance(raw, str):
        result.update(characters=len(raw), fenced=raw.strip().startswith("```"))
        if not raw.strip():
            result["generation_state"] = "whitespace" if raw else "empty"
            return result
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            result.update(json_valid=False, error_offset=exc.pos)
            return result
        except (ValueError, RecursionError):
            result["json_valid"] = False
            return result
    result.update(json_valid=True, root_type=type(raw).__name__)
    if isinstance(raw, dict):
        result.update(missing=[k for k in FIELDS if k not in raw],
                      extra_count=len(set(raw).difference(FIELDS)),
                      types={k: type(raw[k]).__name__ for k in FIELDS if k in raw})
    return result


def describe_error(response):
    from src.providers import error_code

    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return {"error_object": False}
    if not isinstance(error, dict):
        return {"error_object": False}
    message = error.get("message")
    message = message.lower() if isinstance(message, str) else ""
    phrases = ("failed to generate json", "failed to validate json", "invalid json",
               "invalid schema", "unsupported", "response_format", "json_schema",
               "missing", "required", "additional properties", "expected boolean",
               "expected object", "unexpected end", "maximum", "truncated",
               "failed_generation", "strict", *FIELDS)
    result = {"code": error_code(response),
              "message_matches": [p for p in phrases if p in message],
              "message_length": len(message),
              "failed_generation": inspect_generation(error.get("failed_generation"))}
    if error.get("type") in ("invalid_request_error", "server_error", "api_error", "validation_error"):
        result["type"] = error["type"]
    if error.get("param") in ("response_format", "response_format.json_schema",
                             "response_format.json_schema.schema", "messages", "model"):
        result["param"] = error["param"]
    return result


def review_fixture():
    from src.generation.evidence import Draft, normalize, review_request, validated

    text = "Invoice number: INV-314\nVendor: Acorn\nTotal: 84200.00"
    context = dict(question="What is the invoice total? Give the exact amount.",
                   passages=[dict(passage=1, document="A", text=text)])
    rows = [dict(document="scan.pdf", document_id="synthetic", chunk_index=1, page=2,
                 text=normalize(text), visual=True)]
    draft = Draft(status="supported", answer="84200.00", explanation="The total is explicitly labelled.",
                  values=["84200.00"], citations=[dict(passage=1, quote="Total: 84200.00")])
    result = validated(draft, rows, ["scan.pdf"])
    return review_request(context, draft, result)


def check_body(body):
    expected = dict(type="object", properties={k: {"type": "boolean"} for k in FIELDS},
                    required=list(FIELDS), additionalProperties=False)
    fmt = dict(type="json_schema", json_schema=dict(name="Verdict", schema=expected, strict=True))
    require(body["model"] == "openai/gpt-oss-120b" and body["response_format"] == fmt,
            "Unexpected model or Verdict schema. Nothing sent.")
    require(body["reasoning_effort"] == "low" and body["temperature"] == 0
            and body["max_completion_tokens"] == 4096, "Unexpected request settings.")
    messages = body["messages"]
    require([m["role"] for m in messages] == ["system", "user"], "Unexpected messages.")
    instruction, payload = review_fixture()
    require(messages[0]["content"].startswith(instruction)
            and json.loads(messages[1]["content"]) == payload, "Unexpected fixture.")
    return {k: body[k] for k in ("model", "response_format", "temperature",
                                 "reasoning_effort", "max_completion_tokens")}


def probe():
    import httpx
    from src.generation import model_pair
    from src.generation.evidence import Verdict

    prompt, payload = review_fixture()
    receipts = []
    sent = False
    post = httpx.post

    def observe(url, **kwargs):
        nonlocal sent
        require(not sent and url == URL, "Blocked an unexpected request.")
        report("request", check_body(kwargs["json"]))
        sent = True
        response = post(url, **kwargs)
        wire = response.request.content
        require(json.loads(wire) == kwargs["json"], "Serialized request differs.")
        meta = dict(http=response.status_code, request_bytes=len(wire),
                    request_sha256=hashlib.sha256(wire).hexdigest())
        request_id = response.headers.get("x-request-id", "")
        if re.fullmatch(r"req_[a-zA-Z0-9_-]{12,90}", request_id):
            meta["request_id"] = request_id
        report("response", meta)
        if response.status_code != 200:
            report("error", describe_error(response))
        return response

    # Only instrument the isolated runner. Send through V7's real HTTP transport.
    httpx.post = observe
    try:
        verdict = model_pair.ask_model(model_pair.GROQ, prompt, payload, Verdict, receipts)
    except model_pair.InferenceError as exc:
        raise SystemExit("STOP Verdict " + str(exc)) from None
    finally:
        httpx.post = post
    require(sent and len(receipts) == 1 and receipts[0]["validated"]
            and receipts[0]["finish"] == "stop", "Incomplete Verdict receipt.")
    checks = verdict.model_dump()
    report("review", checks)
    require(all(checks.values()), "Valid Verdict rejected the fixture. No answer released.")
    print("AUDIT COMPLETE one synthetic Verdict only. No pipeline or deployment clearance.")



def audit(pool):
    from scripts.evaluate_user_retrieval import corpus
    from src.generation.evidence import passages
    from src.session_documents import Workspace
    from src.retrieval.hybrid_retriever import HybridRetriever
    from config import Config
    retained = total = count = 0
    for name, data, questions in corpus():
        workspace = Workspace(pool)
        try:
            workspace.upload(name, "", data)
            uid = workspace.collection_ids[name]
            engine = HybridRetriever(workspace.embedder, workspace.all_chunks[name], reranker=pool.reranker)
            for i, (question, gold) in enumerate(questions, 1):
                sparse = engine._bm25_search(question, Config.BM25_TOP_K)
                dense = engine.embedder.dense_search(question, uid, top_k=Config.DENSE_TOP_K)
                pool_hits = sorted(engine._rrf(sparse, dense), key=lambda row: row["score"], reverse=True)
                ranked = engine._rerank(question, pool_hits, len(pool_hits))
                context = passages(workspace, [name], question)
                if any(row["document_id"] != uid for row in context):
                    raise ValueError("Foreign passage in context")
                pages = [row["page"] for row in context]
                count += 1
                retained += gold in pages
                total += len(pages)

                def rank(hits):
                    return next((j for j, hit in enumerate(hits, 1)
                                 if hit["metadata"]["page_number"] + 1 == gold), None)

                ranks = [rank(rows) for rows in (sparse, dense, pool_hits, ranked)]
                if ranks[1:] != [1, 1, 1] or gold not in pages:
                    scores = [(hit["metadata"]["page_number"] + 1, round(hit["reranker_score"], 7))
                              for hit in ranked[:5]]
                    print("AUDIT", name, i, "target", gold, "ranks bm25/dense/rrf/rerank", ranks,
                          "page/score", scores, "context", pages)
        finally:
            workspace.clear()
    print("AUDIT retained", retained, "of", count, "in", total, "passages")


def run_container(mode):
    if mode == "retrieval":
        from src.session_documents import resources
        audit(resources)
    else:
        os.environ["GROQ_API_KEY"] = sys.stdin.readline().strip()
        require(os.environ["GROQ_API_KEY"], "Missing credential.")
        probe()


def windows(mode):
    here = Path(__file__).resolve()
    path = here.with_name("validate_uploads.py")
    require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == V7_SHA256,
            "Place this file beside the original V7 validate_uploads.py.")
    spec = importlib.util.spec_from_file_location("v7", path)
    v7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v7)
    v7.launch_command()
    flags = v7.mounts()
    flags += ["--mount", f"type=bind,source={here},target=/app/scripts/diagnose_verdict.py,readonly"]
    key = ""
    if mode == "retrieval":
        flags += ["--network=none"]
    else:
        print("One synthetic Groq Verdict request. Quota or charges may apply. No retry.")
        key = os.environ.pop("GROQ_API_KEY", "").strip()
        if not key:
            require(sys.stdin.isatty(), "Run in an interactive PowerShell window.")
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                key = getpass.getpass("GROQ_API_KEY (hidden): ").strip()
        require(key and key.isascii() and key.isprintable() and " " not in key, "Invalid credential.")
    args = ["docker", "run", "--rm", "--pull=never", "-i", "--cpus=1", "--memory=2g",
            "--memory-swap=2g", "--pids-limit=256", *flags, v7.IMAGE, "python", "-B", "-u",
            "-m", "scripts.diagnose_verdict", "--inside", "--" + mode]
    out = subprocess.run(args, input=(key + "\n").encode(), capture_output=True)
    lines = (out.stdout + b"\n" + out.stderr).decode(errors="replace").splitlines()
    for line in lines:
        if line.startswith(("AUDIT ", "STOP ")):
            print(line.replace(key, "[redacted]") if key else line)
    require(out.returncode == 0, "Diagnostic incomplete. Do not rerun automatically.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for option in ("once", "retrieval"):
        group.add_argument("--" + option, action="store_const", dest="mode", const=option)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        (run_container if args.inside else windows)(args.mode)
    except Exception as exc:
        raise SystemExit("STOP Diagnostic interrupted: " + type(exc).__name__) from None
