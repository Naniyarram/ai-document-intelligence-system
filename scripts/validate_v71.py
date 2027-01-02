"""Validate the V7.1 overlay on the pinned Windows Docker Desktop image."""

import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings

IMAGE = "sha256:82359937186287fec40980155a5d53d77bbde1cee6433b613fd96da758b99e1c"
REVISION = "a08a44278fd843714374c577252e385f618c9068"
BASE = "https://api.groq.com/openai/v1"
QA = ("Draft", "AnswerReview")
SUMMARY = ("OverviewDraft", "SummaryReview")
VISUAL_QA = ("Draft", "VisualReview")
# The final upload batch processes both images before answering its four questions.
UNSUPPORTED = (("unsupported", ("Draft", "Verdict")),)
FINAL = (
    ("batch-scan", ("Visual",)),
    ("dashboard", ("Visual",)),
    ("markdown", QA),
    ("scanned-total", VISUAL_QA),
    ("dashboard-color", VISUAL_QA),
    ("dashboard-table", VISUAL_QA),
)
PENDING = (("notes", QA), ("research", QA), *UNSUPPORTED, *FINAL)
EXPERIENCE = (("work-experience", QA),)
REMAINING = (("skills", QA), ("education", QA), *EXPERIENCE, *PENDING)
REGRESSION = (
    ("scan", ("Visual", *VISUAL_QA)),
    ("chart", ("Visual", *VISUAL_QA)),
    ("structured-summary", SUMMARY),
    *REMAINING,
)
JOURNEYS = {"regression": REGRESSION, "remaining": REMAINING, "experience": EXPERIENCE, "pending": PENDING,
            "unsupported": UNSUPPORTED, "final": FINAL}
PLANS = {
    "offline": (),
    "invoices": ("EvidenceSelection",),
    "resumes": ("EvidenceSelection", "ScoredDraft", "ClaimReview"),
    "summary": SUMMARY,
    **{name: tuple(stage for _, stages in plan for stage in stages) for name, plan in JOURNEYS.items()},
}
ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise SystemExit("STOP " + message)


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=40, stderr=subprocess.DEVNULL)


def mounts(root):
    files = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    require(
        "src/verification/validator.py" in files and "scripts/check_v71.py" in files,
        "Incomplete release manifest.",
    )
    flags = []
    for name, digest in files.items():
        path = (root / "overlay" / name).resolve()
        require(
            path.is_relative_to(root / "overlay")
            and path.is_file()
            and "," not in str(path)
            and path.relative_to(root / "overlay").as_posix() == name
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            "Missing or changed V7.1 file. Extract a clean copy.",
        )
        flags.extend(["--mount", f"type=bind,source={path},target=/app/{name},readonly"])
    return flags


def windows(mode):
    flags = mounts(ROOT)
    require(
        not os.getenv("DOCKER_HOST")
        and docker("context", "inspect", "--format", "{{.Endpoints.docker.Host}}").startswith(
            "npipe://"
        ),
        "Select local Docker Desktop on Windows.",
    )
    image = json.loads(docker("image", "inspect", IMAGE))[0]
    cfg = image["Config"]
    env = dict(item.split("=", 1) for item in cfg["Env"] if "=" in item)
    require(
        image["Id"] == IMAGE
        and image["Os"] == "linux"
        and image["Architecture"] == "amd64"
        and cfg["User"] == "appuser"
        and not cfg.get("Entrypoint")
        and cfg["Cmd"][:3] == ["streamlit", "run", "app.py"]
        and cfg["Labels"]["org.opencontainers.image.revision"] == REVISION
        and env.get("SESSION_AI") == "1"
        and env.get("ENABLE_LOCAL_LLM_FALLBACK") == "false",
        "The local image or its launch settings differ.",
    )
    print("Verified local image and V7.1 files.")
    args = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "-i",
        "--cpus=1",
        "--memory=2g",
        "--memory-swap=2g",
        "--pids-limit=256",
        *flags,
    ]
    key = ""
    if mode == "offline":
        args.append("--network=none")
    else:
        print(
            f"Synthetic {mode}. One catalog lookup and at most {len(PLANS[mode])} Groq calls. "
            "Quota or charges may apply. No retries."
        )
        require(input(f"Type {mode.upper()} to confirm: ").strip() == mode.upper(), "Cancelled.")
        key = os.environ.pop("GROQ_API_KEY", "").strip()
        if not key:
            require(sys.stdin.isatty(), "Use an interactive PowerShell window.")
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                key = getpass.getpass("GROQ_API_KEY (hidden): ").strip()
        require(
            key and key.isascii() and key.isprintable() and " " not in key, "Invalid credential format."
        )
    args.extend([IMAGE, "python", "-B", "-u", "-m", "scripts.validate_v71", "--inside", "--" + mode])
    done = False
    with subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as proc:
        with proc.stdin as stream:
            if key:
                stream.write((key + "\n").encode("ascii"))
        for line in proc.stdout:
            text = line.decode(errors="replace").strip()
            if text.startswith(("CHECK ", "STOP ", "Hybrid retrieval")):
                print(text.replace(key, "[hidden]") if key else text, flush=True)
            done |= text == "CHECK COMPLETE V7.1 " + mode
        status = proc.wait()
    require(status == 0 and done, "Validation incomplete. Do not repeat automatically.")


def rejection_details(response, stage):
    """Only report allowlisted categories. Never print messages or generated text."""
    details = {"stage": stage, "http": response.status_code}
    request_id = response.headers.get("x-request-id", "")
    if re.fullmatch(r"req_[a-zA-Z0-9_-]{12,90}", request_id):
        details["request_id"] = request_id
    try:
        error = response.json()["error"]
    except (KeyError, TypeError, ValueError, RecursionError):
        return details
    if not isinstance(error, dict):
        return details
    if error.get("param") in ("response_format", "response_format.json_schema", "messages", "model",
                               "response_format.json_schema.schema", "reasoning_effort"):
        details["param"] = error["param"]
    if error.get("code") == "json_validate_failed":
        details["code"] = "json_validate_failed"
        raw = error.get("failed_generation")
        if "failed_generation" not in error:
            state = "missing"
        elif raw is None:
            state = "null"
        elif not isinstance(raw, str):
            state = "non_string"
        elif not raw.strip():
            state = "empty"
        else:
            state = "nonempty"
        details["generation_state"] = state
        message = error.get("message")
        if isinstance(message, str):
            details["markers"] = [tag for tag in ("invalid schema", "unsupported", "failed to validate",
                "failed to generate json", "truncated", "max_completion_tokens", "missing property")
                if tag in message.lower()]
    return details


def inside(mode):
    import httpx
    from scripts.check_v71 import check
    from src.generation import evidence
    from src.generation.model_pair import GROQ, GROQ_VISION, InferenceError, structured_output
    from src.verification import claims

    require(__debug__ and os.getenv("SESSION_AI") == "1", "Required image configuration missing.")
    os.environ.pop("GROQ_API_KEY", None)
    if mode != "offline":
        os.environ["GROQ_API_KEY"] = sys.stdin.readline().strip()
    sequence = iter(("catalog", *PLANS[mode]) if mode != "offline" else ())
    plan = JOURNEYS.get(mode, ())
    cases = (case for case, stages in plan for _ in stages)
    original = httpx.Client.send

    def guarded(client, request, **kwargs):
        stage = next(sequence, None)
        require(stage, "Request budget exhausted.")
        if stage == "catalog":
            require(
                request.method == "GET" and str(request.url) == BASE + "/models",
                "Unexpected catalog call.",
            )
        else:
            require(
                request.method == "POST" and str(request.url) == BASE + "/chat/completions",
                "Unexpected provider endpoint.",
            )
            body = json.loads(request.content)
            if plan:
                print("CHECK Starting", next(cases), stage, flush=True)
            if stage == "Visual":
                expected = {"type": "json_object"}
                model = GROQ_VISION
            else:
                if stage == "SummaryReview":
                    items = json.loads(body["messages"][-1]["content"])["claims"]
                    require(len(items) <= 25 and all(row["claim_id"] == f"claim_{i}"
                            for i, row in enumerate(items, 1)), "Unexpected summary claim keys.")
                    schema = claims.summary_review_schema(items)
                elif stage == "OverviewDraft":
                    # The packaged two-column fixture must use the multi-topic contract.
                    schema = evidence.MultiTopicDraft
                else:
                    schema = getattr(evidence if stage in ("Draft", "Verdict") else claims, stage)
                expected = {"type": "json_schema", "json_schema": structured_output(schema)}
                model = GROQ
            if stage == "Verdict":
                require(
                    evidence.VERDICT_FORMAT in body["messages"][0]["content"],
                    "Expected the single-document review. Retry or changed prompt blocked.",
                )
            elif stage == "AnswerReview":
                from src.verification.validator import ANSWER_REVIEW

                require(body["messages"][0]["content"].startswith(ANSWER_REVIEW),
                        "Expected the focused answer review. Retry or changed prompt blocked.")
            elif stage == "VisualReview":
                from src.verification.validator import VISUAL_REVIEW

                require(body["messages"][0]["content"].startswith(VISUAL_REVIEW),
                        "Expected the visual review. Retry or changed prompt blocked.")
            elif stage == "SummaryReview":
                from src.verification.validator import SUMMARY_REVIEW

                require(body["messages"][0]["content"].startswith(SUMMARY_REVIEW),
                        "Expected the summary review. Retry or changed prompt blocked.")
            require(
                body["model"] == model and body["response_format"] == expected,
                "Unexpected model or schema.",
            )
        kwargs["follow_redirects"] = False
        response = original(client, request, **kwargs)
        print("CHECK", stage, "HTTP", response.status_code, flush=True)
        if response.status_code != 200:
            print("CHECK Rejection", json.dumps(rejection_details(response, stage)), flush=True)
        return response

    httpx.Client.send = guarded
    try:
        check(mode)
        require(next(sequence, None) is None, "Missing provider operations.")
    except InferenceError as exc:
        raise SystemExit("STOP " + str(exc)) from None
    finally:
        httpx.Client.send = original
        os.environ.pop("GROQ_API_KEY", None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    flags = parser.add_mutually_exclusive_group()
    for name in PLANS:
        flags.add_argument("--" + name, action="store_const", const=name, dest="mode")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    try:
        (inside if options.inside else windows)(options.mode or "offline")
    except Exception as exc:
        frame = exc.__traceback__
        while frame.tb_next:
            frame = frame.tb_next
        raise SystemExit(
            f"STOP {type(exc).__name__} in {Path(frame.tb_frame.f_code.co_filename).name} "
            f"line {frame.tb_lineno}."
        ) from None
