"""
Analysis jobs: a POST that may take longer than a request should creates a job and returns its id at once; the work
runs elsewhere and GET /api/v1/jobs/{id} reads its state and, when done, its result.

A job is one JSON object (s3://<bucket>/<JOBS_PREFIX><id>.json):
  {"id", "kind", "status": queued|running|done|failed, "request", "created_at", "started_at", "finished_at",
   "result" | "error", "runner"}

Where the work runs:
  * analysis jobs (kind analysis.*): in this API function, invoked again asynchronously with {"phd_job": id}
    (on Lambda), or in a background thread (local run);
  * normalization runs: in the normalizer function, which updates the same JSON (normalizer/handler.py).
Without a bucket (local development and tests) jobs live in memory.
"""
import json
import os
import threading
import traceback
import uuid
from datetime import datetime, timezone
from typing import Callable

from . import config

RUNNERS: dict[str, Callable[[dict], dict]] = {}  # kind -> function(request) -> result, registered by the routers


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _S3Store:
    def key(self, job_id: str) -> str:
        return f"{config.JOBS_PREFIX}{job_id}.json"

    def put(self, job: dict) -> None:
        from .aws import client
        client("s3").put_object(Bucket=config.BUCKET, Key=self.key(job["id"]), Body=json.dumps(job, default=str).encode(),
                                ContentType="application/json")

    def get(self, job_id: str) -> dict | None:
        from .aws import client
        try:
            return json.loads(client("s3").get_object(Bucket=config.BUCKET, Key=self.key(job_id))["Body"].read())
        except client("s3").exceptions.NoSuchKey:
            return None


class _MemoryStore:
    def __init__(self):
        self.jobs: dict[str, dict] = {}

    def put(self, job: dict) -> None:
        self.jobs[job["id"]] = json.loads(json.dumps(job, default=str))

    def get(self, job_id: str) -> dict | None:
        return self.jobs.get(job_id)


store = _S3Store() if config.BUCKET else _MemoryStore()


def create(kind: str, request: dict, runner: str = "api") -> dict:
    job = {"id": uuid.uuid4().hex, "kind": kind, "status": "queued", "request": request, "created_at": now_iso(),
           "runner": runner}
    store.put(job)
    return job


def get(job_id: str) -> dict | None:
    return store.get(job_id) if job_id.isalnum() and len(job_id) == 32 else None


def execute(job_id: str) -> dict:
    """Run a queued analysis job here and store its outcome."""
    job = store.get(job_id)
    if job is None:
        raise LookupError(f"no job {job_id}")
    if job["status"] != "queued":
        return job  # an asynchronous invocation can be delivered twice
    job.update(status="running", started_at=now_iso())
    store.put(job)
    try:
        job["result"] = RUNNERS[job["kind"]](job["request"])
        job["status"] = "done"
    except Exception as e:  # the job records the failure; the caller reads it from GET /jobs/{id}
        job.update(status="failed", error=f"{type(e).__name__}: {e}")
        traceback.print_exc()
    job["finished_at"] = now_iso()
    store.put(job)
    return job


def dispatch(job: dict) -> None:
    """Start a queued analysis job: an asynchronous invocation of this function on Lambda, a thread otherwise."""
    function = os.getenv("AWS_LAMBDA_FUNCTION_NAME")
    if function:
        from .aws import invoke_async
        invoke_async(function, {"phd_job": job["id"]})
    else:
        threading.Thread(target=execute, args=(job["id"],), daemon=True).start()


def public(job: dict) -> dict:
    """The job as GET /jobs/{id} returns it, with the URL of the job itself."""
    return {**job, "url": f"{config.API_PREFIX}/jobs/{job['id']}"}
