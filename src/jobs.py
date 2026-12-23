from src.telemetry import trace, job_id, timed
import hashlib
import json
import os
import time
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, BadZipFile
from io import BytesIO

from celery import Celery
from redis import Redis

from config import Config

BROKER = os.getenv("REDIS_URL", "redis://localhost:6379/0")
app = Celery("documents", broker=BROKER)
app.conf.update(
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_ignore_result=True,
    task_reject_on_worker_lost=True,
    task_publish_retry=False,
    broker_transport_options={"visibility_timeout": 3600},
    task_time_limit=1800,
)
redis = Redis.from_url(BROKER, socket_connect_timeout=3, socket_timeout=5)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def root(scope):
    path = Path(os.getenv("STORE_DIR", "data/store")) / digest(scope.encode())
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(path, data):
    temp = path.with_suffix("." + uuid4().hex)
    temp.write_text(json.dumps(data))
    temp.replace(path)


def validate_file(name, data):
    ext = Path(name).suffix.lower().lstrip(".")
    if not data or len(data) > Config.MAX_UPLOAD_MB * 1048576:
        raise ValueError("Empty or oversized document")
    if (
        not name
        or len(name) > 160
        or any(c in name for c in "/\\\0")
        or ext not in Config.SUPPORTED_FORMATS
    ):
        raise ValueError("Unsupported file format")
    magic = {
        "pdf": b"%PDF-",
        "jpg": b"\xff\xd8\xff",
        "jpeg": b"\xff\xd8\xff",
        "png": b"\x89PNG\r\n\x1a\n",
    }
    if ext in magic and not data.startswith(magic[ext]):
        raise ValueError("Signature mismatch")
    if ext in ("doc", "xls"):
        raise ValueError("Convert to OOXML first")
    if ext in ("txt", "csv") and b"\0" in data:
        raise ValueError("Binary text input")
    office = {
        "docx": "word/document.xml",
        "xlsx": "xl/workbook.xml",
        "pptx": "ppt/presentation.xml",
    }
    if ext in office:
        try:
            with ZipFile(BytesIO(data)) as z:
                if (
                    office[ext] not in z.namelist()
                    or sum(i.file_size for i in z.infolist()) > 128 * 1048576
                ):
                    raise ValueError("Invalid office archive")
        except BadZipFile:
            raise ValueError("Invalid office archive") from None


def versions(scope):
    return sorted(
        (json.loads(p.read_text()) for p in root(scope).glob("*.json")),
        key=lambda job: job["created"],
    )


def current(scope):
    return {j["filename"]: j for j in versions(scope) if j["state"] == "completed"}


def register(scope, name, data):
    validate_file(name, data)
    directory = root(scope)
    checksum = digest(data)
    for job in reversed(versions(scope)):
        if job["sha256"] == checksum and job["state"] in {
            "queued",
            "processing",
            "completed",
        }:
            return job, False
    uid = uuid4().hex
    (directory / (uid + Path(name).suffix)).write_bytes(data)
    job = dict(
        id=uid,
        filename=name,
        sha256=checksum,
        created=time.time(),
        trace=trace.get() or uuid4().hex,
        state="queued",
    )
    path = directory / (uid + ".json")
    save(path, job)
    return job, True


def process(directory, job, pipeline):
    token = trace.set(job["trace"])
    task = job_id.set(job["id"])
    try:
        return _process(directory, job, pipeline)
    finally:
        job_id.reset(task)
        trace.reset(token)


@timed("job")
def _process(directory, job, pipeline):
    uid = job["id"]
    path = directory / (uid + ".json")
    save(path, dict(job, state="processing"))
    summary = pipeline.index(str(directory / (uid + Path(job["filename"]).suffix)), uid)
    summary["filename"] = job["filename"]
    completed = dict(job, state="completed", summary=summary)
    save(path, completed)
    return completed


def submit(scope, name, data):
    directory = root(scope)
    with redis.lock("submit:" + directory.name, timeout=30, blocking_timeout=5):
        job, created = register(scope, name, data)
        if not created:
            return job
        uid = job["id"]
        path = directory / (uid + ".json")
        try:
            ingest.apply_async(args=(directory.name, uid), task_id=uid)
        except Exception:
            save(path, dict(job, state="failed"))
            raise
        return job


@app.task(bind=True, max_retries=2)
def ingest(self, owner, uid):
    from pipeline import DocumentPipeline

    directory = Path(os.getenv("STORE_DIR", "data/store")) / owner
    path = directory / (uid + ".json")
    with redis.lock("ingest:" + uid, timeout=1850, blocking_timeout=1860):
        job = json.loads(path.read_text())
        if job["state"] in {"completed", "removed"}:
            return
        try:
            process(directory, job, DocumentPipeline())
        except Exception as exc:
            retry = (
                not isinstance(exc, ValueError)
                and self.request.retries < self.max_retries
            )
            save(
                path,
                dict(
                    job, state="queued" if retry else "failed", error=type(exc).__name__
                ),
            )
            if retry:
                raise self.retry(countdown=2**self.request.retries)
