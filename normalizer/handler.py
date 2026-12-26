"""Lambda entry points: incremental normalization and daily compaction of the normalized files."""
import json
import time

from botocore.exceptions import ClientError

from analysis import compact_normalized, normalize_data
from utils.s3_upload import S3_BUCKET_NAME, S3_JSON_PATH, raise_if_failed_saves, reset_failed_saves, s3_client

_LOCK_HELD = ("PreconditionFailed", "ConditionalRequestConflict")


def _lock_key(name: str) -> str:
    return f"{S3_JSON_PATH.rstrip('/')}/{name}.lock"


def acquire_lock(name: str, ttl_seconds: float) -> bool:
    """
    Take an S3 lock object, False if another run holds it. Two overlapping runs would normalize the
    same raw files twice, and Lambda reserved concurrency is not available on this account.

    The object is created with a conditional write, so only one run can win. A lock past its expiry
    belongs to a run that timed out or crashed and is taken over.
    """
    key, now = _lock_key(name), time.time()
    body = json.dumps({"expires": now + ttl_seconds})
    try:
        s3_client.put_object(Bucket=S3_BUCKET_NAME, Key=key, Body=body, IfNoneMatch="*")
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] not in _LOCK_HELD:
            raise
    try:
        expires = json.loads(s3_client.get_object(Bucket=S3_BUCKET_NAME, Key=key)["Body"].read())["expires"]
    except Exception:
        expires = 0  # unreadable lock: treat as stale
    if expires > now:
        return False
    s3_client.put_object(Bucket=S3_BUCKET_NAME, Key=key, Body=body)
    return True


def release_lock(name: str) -> None:
    s3_client.delete_object(Bucket=S3_BUCKET_NAME, Key=_lock_key(name))


def _run_locked(name: str, context, task) -> dict:
    ttl = context.get_remaining_time_in_millis() / 1000 + 30 if context else 960
    if not acquire_lock(name, ttl):
        print(f"{name}: another run is in progress, skipping")
        return {"status": "skipped"}
    reset_failed_saves()
    try:
        task()
    finally:
        release_lock(name)
    raise_if_failed_saves()  # an upload that failed must not look like a successful run
    return {"status": "ok"}


def normalize_handler(event, context):
    """Normalize the raw files that arrived since each source's watermark; {"phd_job": id} is a run the API started."""
    if isinstance(event, dict) and event.get("phd_job"):
        return run_job(event["phd_job"], event.get("jobs_prefix", "api/jobs/"), context, bool(event.get("continue")))
    return _run_locked("normalize", context, lambda: normalize_data.run_normalization(only_today=True))


# ---- runs started from the API (POST /api/v1/normalization/runs): the job JSON is shared with the API ----

LOCK_WAIT_S = 240  # a scheduled run holds the lock for well under a minute; wait for it rather than fail


def _job_key(prefix: str, job_id: str) -> str:
    return f"{prefix.strip('/')}/{job_id}.json"


def _put_job(prefix: str, job: dict) -> None:
    s3_client.put_object(Bucket=S3_BUCKET_NAME, Key=_job_key(prefix, job["id"]), Body=json.dumps(job, default=str).encode(),
                         ContentType="application/json")


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _with_lock_retry(task, wait_s: float = LOCK_WAIT_S):
    """Run task, which takes the normalize lock itself and gives up (SystemExit / 'skipped') while another run holds it."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            out = task()
            if out != "skipped":
                return out
        except SystemExit as e:
            if "running right now" not in str(e):
                raise RuntimeError(str(e)) from None
        if time.monotonic() > deadline:
            raise RuntimeError("the scheduled normalization kept the lock; try again later")
        time.sleep(15)


CONTINUE_BELOW_S = 360  # with less time left, the remaining days go to a fresh invocation of this function


def run_job(job_id: str, prefix: str, context, continuation: bool = False) -> dict:
    """
    Run a normalization job. A reprocessing of several days runs them one after the other; when the time left in this
    invocation gets short, it invokes the function again for the remaining days (same job), so no day is cut off.
    """
    import contextlib
    import io
    job = json.loads(s3_client.get_object(Bucket=S3_BUCKET_NAME, Key=_job_key(prefix, job_id))["Body"].read())
    expected = "running" if continuation else "queued"
    if job.get("status") != expected:
        return {"status": job.get("status")}  # an asynchronous invocation can be delivered twice
    if not continuation:
        job.update(status="running", started_at=_now_iso())
        _put_job(prefix, job)
    req, log = job["request"], io.StringIO()
    result = job.get("result") or {}
    try:
        with contextlib.redirect_stdout(log):
            if req["mode"] == "incremental":
                _with_lock_retry(lambda: _run_locked("normalize", context,
                                                     lambda: normalize_data.run_normalization(only_today=True))["status"])
                result = {"mode": "incremental"}
            else:
                from analysis import renormalize_day
                done = list(result.get("days", []))
                for day in [d for d in req["days"] if d not in done]:
                    if context and done != result.get("days", []) and context.get_remaining_time_in_millis() / 1000 < CONTINUE_BELOW_S:
                        job["result"] = {**result, "mode": "reprocess", "source": req["source"], "days": done,
                                         "log": (result.get("log", "") + log.getvalue())[-20000:]}
                        _put_job(prefix, job)
                        import boto3
                        boto3.client("lambda").invoke(FunctionName=context.function_name, InvocationType="Event",
                                                      Payload=json.dumps({"phd_job": job_id, "jobs_prefix": prefix,
                                                                          "continue": True}).encode())
                        return {"status": "continued"}
                    _with_lock_retry(lambda: renormalize_day.run(req["source"], day, apply=True))
                    done.append(day)
                result = {**result, "mode": "reprocess", "source": req["source"], "days": done}
        job["status"] = "done"
    except BaseException as e:  # SystemExit from the reprocessing as well
        job.update(status="failed", error=f"{type(e).__name__}: {e}")
    job["result"] = {**result, "log": (result.get("log", "") + log.getvalue())[-20000:]}
    job["finished_at"] = _now_iso()
    _put_job(prefix, job)
    return {"status": job["status"]}


def compact_handler(event, context):
    """Merge the small per-run files of closed days into one file per source and day."""
    return _run_locked("compact", context, compact_normalized.run)


def _compact_hourly():
    compact_normalized.run_hourly()
    compact_normalized.run_siri_hourly()


def compact_hourly_handler(event, context):
    """Merge the per-run files of closed hours into one file per source, folder and hour."""
    return _run_locked("compact_hourly", context, _compact_hourly)
