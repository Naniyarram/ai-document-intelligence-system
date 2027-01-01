"""Run the tested Streamlit image on the Windows PC. No Azure commands."""
import argparse
import hashlib
import getpass
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import warnings

COMMIT = "8784a63e451abcceee18eac4a137b1248eb6ba5f"
IMAGE = "sha256:8878713a5cf86c8f2b0248ba64f3263eb4fcf28f1749eccd88f4229c784eeee7"
HOST = "127.0.0.1"
SAMPLES = {'profile-a.pdf': '69eeb3a4af1bcd161bfc2fd30d2d46e449522efcb6f261a315b46f8fbd61de60', 'profile-b.pdf': '5394616dc074a38e52c65b120d2bc922ad6319ef3af1ec79eb0d58c1f7d1ecfe'}
ROOT = Path(__file__).resolve().parent
DOCUMENTS = r"""
import os, sys
key = sys.stdin.readline().strip()
if not key:
    sys.exit("Missing credential")
os.environ["GROQ_API_KEY"] = key
os.execvp(sys.argv[1], sys.argv[1:])
"""

SYNTHETIC = r"""
import json, os, sys, threading
import httpx
from streamlit.web.cli import main

key = sys.stdin.readline().strip()
if not key:
    sys.exit("Missing credential")
os.environ["GROQ_API_KEY"] = key
del key

os.environ["DOCAI_SYNTHETIC_CHECK"] = "1"
# Limit the whole Streamlit process, including reruns and additional tabs.
stages = ["EvidenceSelection", "ScoredDraft", "ClaimReview"]
profiles = {
    "Data Engineer Built SQL pipelines and deployed Python services on Azure.",
    "Data Analyst Created SQL reports and automated Python analysis in Tableau.",
}
question = "Compare their SQL experience for an analytics role. Cite both profiles."
rubric = {"target":"Analytics", "criteria":[{"weight":100, "name":"Applied SQL"}]}
lock = threading.Lock()
send = httpx.Client.send

def check(condition):
    if not condition:
        from src.generation.model_pair import InferenceError
        raise InferenceError("Synthetic test restriction. This session accepts only the supplied profiles, "
                             "SQL question and custom rubric once. No request sent for this step.")

def limited(client, request, **kwargs):
    check(request.method == "POST" and str(request.url) == "https://api.groq.com/openai/v1/chat/completions")
    data = json.loads(request.content)
    fmt = data["response_format"]
    check(data["model"] == "openai/gpt-oss-120b" and fmt["type"] == "json_schema")
    schema = fmt["json_schema"]
    stage = schema["name"]
    check(schema["strict"] is True)
    payload = json.loads(data["messages"][-1]["content"])
    check(payload.get("question", "").strip() == question and payload.get("rubric") == rubric)
    if stage in ("EvidenceSelection", "ClaimReview"):
        rows = payload["passages"]
        check(len(rows) == 2 and {" ".join(row["text"].split()) for row in rows} == profiles)
    with lock:
        check(stages and stages[0] == stage)
        stages.pop(0)
    kwargs["follow_redirects"] = False
    response = send(client, request, **kwargs)
    print("AUDIT", stage, response.status_code, flush=True)
    return response

httpx.Client.send = limited
sys.argv = sys.argv[1:]
main()
"""


# Run the actual UI once. Keep all draft text and source material in process memory.
SUMMARY_CHECK = r"""
import json, os, sys, threading
import httpx
from streamlit.web.cli import main
from src.generation import evidence as ev, model_pair

os.environ["GROQ_API_KEY"] = sys.stdin.readline().strip()
stages = ["OverviewDraft", "SummaryReview"]
lock = threading.Lock()
send = httpx.Client.send
question = "Explain the document in structured way?"
os.environ["DOCAI_SUMMARY_QUESTION"] = question

def inspect_draft(response, payload):
    raw = response.json()["choices"][0]["message"]["content"]
    schema = ev.MultiTopicDraft if "headings" in payload else ev.OverviewDraft
    draft = model_pair.decode_output(raw, schema)
    excerpts = {row["excerpt_id"]: row["text"] for row in payload["excerpts"]}
    if not draft.answers:
        print("AUDIT abstention proposed", flush=True)
        return
    sections = draft.answers[0].sections
    lines = ev.overview_lines(sections)
    print("AUDIT sections", len(lines), "excerpts", len(excerpts), flush=True)
    for i, (section, line) in enumerate(zip(sections, lines, strict=True), 1):
        ids = section.excerpt_ids
        valid = len(set(ids)) == len(ids) and set(ids) <= excerpts.keys()
        if not valid:
            print("AUDIT section", i, "invalid references", flush=True)
            continue
        facts = set().union(*(ev.prose_facts(excerpts[j]) for j in ids))
        missing = ev.prose_facts(line) - facts
        print("AUDIT section", i, "references", len(ids), "outline", line != ev.normalize(section.line),
              "missing", len(missing), "inline", bool(ev.INLINE_CITATION.search(line)), flush=True)

def limited(client, request, **kwargs):
    data = json.loads(request.content)
    fmt = data.get("response_format", {})
    schema = fmt.get("json_schema", {})
    stage = schema.get("name")
    payload = json.loads(data["messages"][-1]["content"])
    with lock:
        if not (request.method == "POST" and str(request.url) == model_pair.GROQ_URL + "/chat/completions"
                and data.get("model") == model_pair.GROQ and fmt.get("type") == "json_schema"
                and schema.get("strict") is True and stages and stages[0] == stage
                and payload.get("question") == question):
            raise model_pair.InferenceError("Summary check blocked an unexpected request. No retry.")
        stages.pop(0)
        os.environ["DOCAI_SUMMARY_STARTED"] = "1"
    kwargs["follow_redirects"] = False
    response = send(client, request, **kwargs)
    print("AUDIT", stage, response.status_code, flush=True)
    if stage == "OverviewDraft" and response.status_code == 200:
        try:
            inspect_draft(response, payload)
        except (model_pair.InferenceError, KeyError, IndexError, TypeError, ValueError):
            print("AUDIT draft unavailable for inspection", flush=True)
    return response

httpx.Client.send = limited
sys.argv = sys.argv[1:]
main()
"""


def require(ok, message):
    if not ok:
        sys.exit("STOP " + message)


def docker(*args):
    return subprocess.check_output(["docker", *args], timeout=40, text=True).strip()


def local_only():
    require(not os.getenv("DOCKER_HOST") and docker(
        "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"
    ).startswith("npipe://"), "Select local Docker Desktop on Windows.")


def identify(port):
    local_only()
    require(0 < port <= 65535, "Invalid host port.")
    for cid in docker("ps", "--quiet").split():
        ports = json.loads(docker("inspect", "--format", "{{json .NetworkSettings.Ports}}", cid))
        bindings = (ports or {}).get("8501/tcp") or []
        if not any(b["HostPort"] == str(port) for b in bindings):
            continue
        # Inspect only the matching container. Never print command arguments or environment.
        cmd = docker("inspect", "--format", "{{json .Config.Cmd}}", cid)
        guarded = ("Browser check blocked an unexpected request" in cmd or
                   "DOCAI_SYNTHETIC_CHECK" in cmd)
        summary = "Summary check blocked an unexpected request" in cmd or "DOCAI_SUMMARY_QUESTION" in cmd
        print("Streamlit:", "streamlit" in cmd, "Known synthetic guard:", guarded,
              "Known summary guard:", summary)
        return
    print("No running Docker mapping for that host port. Previous launcher unknown.")


def launch_command():
    local_only()
    item = json.loads(docker("image", "inspect", IMAGE))[0]
    config = item["Config"]
    settings = dict(entry.split("=", 1) for entry in config["Env"] if "=" in entry)
    cmd = config["Cmd"]
    require(item["Id"] == IMAGE and config["Labels"]["org.opencontainers.image.revision"] == COMMIT
            and (item["Os"], item["Architecture"]) == ("linux", "amd64")
            and config["User"] == "appuser" and settings.get("SESSION_AI") == "1"
            and settings.get("ENABLE_LOCAL_LLM_FALLBACK") == "false"
            and "GROQ_API_KEY" not in settings and config.get("WorkingDir") == "/app"
            and not config.get("Entrypoint") and cmd[:3] == ["streamlit", "run", "app.py"],
            "Image identity or launch settings differ from the approved local build.")
    return cmd


def wait_ready(process, cidfile):
    deadline = time.monotonic() + 120
    port = None
    while time.monotonic() < deadline:
        require(process.poll() is None, "Docker stopped before Streamlit became ready.")
        if port is None and cidfile.exists():
            cid = cidfile.read_text().strip()
            if re.fullmatch("[0-9a-f]{64}", cid):
                ports = json.loads(docker("inspect", "--format", "{{json .NetworkSettings.Ports}}", cid))
                bindings = (ports or {}).get("8501/tcp")
                if bindings:
                    require(len(bindings) == 1 and bindings[0]["HostIp"] == HOST,
                            "Expected a loopback-only port.")
                    port = int(bindings[0]["HostPort"])
        if port:
            conn = HTTPConnection(HOST, port, timeout=3)
            try:
                conn.request("GET", "/_stcore/health")
                res = conn.getresponse()
                if res.status == 200 and res.read(32).strip() == b"ok":
                    return port
            except (OSError, HTTPException):
                pass
            finally:
                conn.close()
        time.sleep(1)
    sys.exit("STOP Streamlit did not become healthy in two minutes.")


def mounts():
    files = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    expected = {"src/comparison.py", "src/generation/evidence.py", "ui/questions.py",
                "src/generation/model_pair.py", "scripts/check_intelligence.py",
                "src/verification/validator.py", "src/verification/claims.py", "src/session_documents.py",
                "src/ingestion/guarded.py", "src/extraction/structured.py", "ui/documents.py"}
    require(set(files) == expected, "Unexpected or incomplete overlay.")
    options = []
    for rel, digest in files.items():
        path = ROOT / "overlay" / rel
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Changed candidate file.")
        options.extend(["--mount", f"type=bind,src={path},dst=/app/{rel},readonly"])
    return options


def run(cmd, key, cidfile, mode, *, inspect_value=False):
    launcher = {"documents": DOCUMENTS, "synthetic": SYNTHETIC, "summary-check": SUMMARY_CHECK}[mode]
    args = ["docker", "run", "--rm", "--pull=never", "-i", "--cidfile", str(cidfile),
            "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
            "--log-driver=none", "--cpus=1", "--memory=2g", "--memory-swap=2g", "--pids-limit=256",
            "--env", "STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=true", "--env", "STREAMLIT_SERVER_ENABLE_CORS=true",
            *(["--env", "DOCAI_LOCAL_INSPECT_VALUE=1"] if inspect_value else []),
            "--publish", HOST + "::8501", *mounts(), IMAGE, "python", "-B", "-c",
            launcher, *cmd]
    env = os.environ.copy()
    env.pop("GROQ_API_KEY", None)
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    try:
        with proc.stdin as stream:
            stream.write((key + "\n").encode("ascii"))
        port = wait_ready(proc, cidfile)
        print(f"Mode {mode} | Open http://{HOST}:{port}/ in your browser.")
        if mode == "synthetic":
            print("Restricted SQL fixture only. Use --documents for normal uploads.")
            print("Synthetic files:", ROOT / "samples")
        input("Keep this window open. Press Enter only after testing to stop this container. ")
        require(proc.poll() is None, "The container exited during testing. Check Docker Desktop.")
    finally:
        if cidfile.exists():
            cid = cidfile.read_text().strip()
            if re.fullmatch("[0-9a-f]{64}", cid) and proc.poll() is None:
                print("Stopping this test container", cid[:12], flush=True)
                docker("stop", "--time", "10", cid)
                proc.wait(timeout=30)


# Exercise local components only. No application session or answer can be published.
PDF_PROBE = r"""
import os, sys, uuid
from src.ingestion.guarded import parse, MAX_MB
from src.session_documents import Resources, DocumentPage, chunk_inputs
from src.chunking.semantic_chunker import SemanticChunker
from src.retrieval.hybrid_retriever import HybridRetriever

def check(ok):
    if not ok:
        raise RuntimeError()

stage = "extraction"
try:
    raw = sys.stdin.buffer.read(MAX_MB * 1024**2 + 1)
    pages = parse("check.pdf", "application/pdf", raw, previews=True)
    visual = sum("image_bytes" in page for page in pages)
    print("CHECK parsed", len(pages), "visual pages", visual, flush=True)
    stage = "chunking"
    uid = uuid.uuid4().hex
    source = [DocumentPage(uid, **page) for page in pages]
    chunks = SemanticChunker().chunk(list(chunk_inputs(source)))
    check(0 < len(chunks) <= 128 and
          {c.page_number for c in chunks} == {p.page_number for p in source})
    stage = "models"
    pool = Resources()
    encoder = pool.models()
    try:
        stage = "index"
        check(encoder.index(chunks, uid) == len(chunks))
        print("CHECK verified passages", len(chunks), flush=True)
        stage = "retrieval"
        engine = HybridRetriever(encoder, chunks, reranker=pool.reranker)
        hits = engine.retrieve("What is the total amount?", uid, top_k=3, fusion="rrf")
        check(hits and all(h["metadata"]["source_file"] == uid and
              "reranker_score" in h and chunks[h["metadata"]["chunk_index"]].text == h["text"]
              for h in hits))
    finally:
        pool.discard(uid)
    stage = "cleanup"
    check(not pool.pending and not encoder.get_collection_names())
except Exception:
    print("STOP", stage)
    sys.exit(1)
print("PASS local PDF retrieval and cleanup")
"""


def check_pdf(path):
    require(path.suffix.lower() == ".pdf" and path.is_file()
            and 0 < path.stat().st_size <= 5 * 1024**2, "Select a PDF up to 5 MiB.")
    args = ["docker", "run", "--rm", "--pull=never", "--network=none", "-i",
            "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
            "--log-driver=none", "--cpus=1", "--memory=2g", "--memory-swap=2g",
            "--pids-limit=256", *mounts(), IMAGE, "python", "-B", "-c", PDF_PROBE]
    print("Offline PDF check. No network, Groq calls, visual interpretation or answers.")
    result = subprocess.run(args, input=path.read_bytes(), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    passed = False
    for line in result.stdout.decode("utf-8", errors="replace").splitlines():
        if re.fullmatch(r"CHECK (parsed \d+ visual pages \d+|verified passages \d+)|"
                        r"STOP (extraction|chunking|models|index|retrieval|cleanup)|"
                        r"PASS local PDF retrieval and cleanup", line):
            print(line)
            passed |= line.startswith("PASS ")
    require(result.returncode == 0 and passed, "Local PDF check incomplete.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    parser.set_defaults(mode="documents")
    mode.add_argument("--identify", type=int, metavar="PORT", help="Read-only check of a running browser session")
    mode.add_argument("--check-pdf", type=Path, help="Test one PDF locally without provider access")
    mode.add_argument("--documents", dest="mode", action="store_const", const="documents",
                      help="Normal application with consented Groq requests (default)")
    mode.add_argument("--synthetic", dest="mode", action="store_const", const="synthetic",
                      help="Diagnostic only. Fixed two-profile SQL validation")
    mode.add_argument("--summary-check", dest="mode", action="store_const", const="summary-check",
                      help="Diagnostic only. One fixed question, no free-form input")
    parser.add_argument("--inspect-value", action="store_true",
                        help="Show a rejected value privately in this local document session")
    options = parser.parse_args()
    if options.inspect_value:
        require(options.mode == "documents" and options.check_pdf is None and options.identify is None,
                "Private inspection requires document mode.")
        print("Local inspection enabled. Rejected values can appear in this browser. Do not share the panel.")
    if options.identify is not None:
        return identify(options.identify)
    cmd = launch_command()
    print("Verified base image", IMAGE)
    if options.check_pdf is not None:
        return check_pdf(options.check_pdf)
    if options.mode == "synthetic":
        for name, expected in SAMPLES.items():
            path = ROOT / "samples" / name
            require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "Unexpected sample file.")
        print("Synthetic test only. One scored SQL comparison, up to three Groq calls.")
        approval = "COMPARE"
    elif options.mode == "summary-check":
        print("Fixed diagnostic only. At most two Groq calls. No retries or visual uploads.")
        print("Use only an authorized text PDF. The question and selected excerpts go to Groq.")
        print("The question is locked. For normal questions use --documents.")
        approval = "SUMMARY"
    else:
        print("Document mode. Ask your own questions. Use only authorized non-sensitive documents.")
        print("Consented passages, questions and visual pages go to Groq. Normal application limits apply.")
        approval = "DOCUMENTS"
    print("Provider quota or charges may apply. No Azure changes.")
    require(input(f"Type {approval} to start: ").strip() == approval, "Cancelled.")
    key = os.environ.pop("GROQ_API_KEY", "").strip()
    if not key:
        require(sys.stdin.isatty(), "Run in an interactive PowerShell terminal.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("GROQ_API_KEY (hidden): ").strip()
    require(key and key.isascii() and key.isprintable() and " " not in key, "Invalid credential format.")
    with tempfile.TemporaryDirectory() as temp:
        run(cmd, key, Path(temp) / "container.id", options.mode, inspect_value=options.inspect_value)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Check Docker Desktop for a remaining test container.")
    except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError,
            subprocess.SubprocessError, getpass.GetPassWarning) as exc:
        sys.exit(f"STOP {type(exc).__name__}. Check Docker Desktop and the local image.")
