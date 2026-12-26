"""AWS calls of the system endpoints: stack lookups, schedule and function state (read only), jobs, logs, S3 freshness."""
import functools
import json
import re
import time
from datetime import datetime, timedelta, timezone

import boto3

from monitor import checks

from . import config


@functools.lru_cache(maxsize=None)
def client(name: str):
    return boto3.client(name, region_name=config.REGION)


_stack_cache: dict[str, tuple[float, dict[str, str]]] = {}


def physical_ids(stack: str) -> dict[str, str]:
    """Logical id -> physical name of every resource of a stack (cached 10 min)."""
    hit = _stack_cache.get(stack)
    if hit and time.monotonic() - hit[0] < 600:
        return hit[1]
    res = client("cloudformation").describe_stack_resources(StackName=stack)["StackResources"]
    ids = {r["LogicalResourceId"]: r["PhysicalResourceId"] for r in res}
    _stack_cache[stack] = (time.monotonic(), ids)
    return ids


def physical_id(stack: str, logical: str) -> str:
    ids = physical_ids(stack)
    if logical not in ids:
        raise LookupError(f"{logical} is not a resource of stack {stack}")
    return ids[logical]


# ---- schedules ----

def get_schedule(name: str) -> dict:
    return client("scheduler").get_schedule(Name=name)


# ---- functions ----

def function_configuration(name: str) -> dict:
    return client("lambda").get_function_configuration(FunctionName=name)


def invoke_async(function: str, payload: dict) -> None:
    client("lambda").invoke(FunctionName=function, InvocationType="Event", Payload=json.dumps(payload).encode())


# ---- freshness and completeness from the S3 file listing (same rules as the data monitor) ----

def _keys(prefix: str, start_after: str | None = None):
    kw = {"Bucket": config.BUCKET, "Prefix": prefix}
    if start_after:
        kw["StartAfter"] = start_after
    for page in client("s3").get_paginator("list_objects_v2").paginate(**kw):
        yield from page.get("Contents", [])


def newest_file(source: checks.Source, now: datetime) -> datetime | None:
    lookback = source.stale_after_s + 600
    newest = None
    for day in checks.day_folders(now, lookback):
        base = f"{config.PARQUET_PATH}/{source.folder}/{day}/"
        for obj in _keys(base + source.name_prefix, base + checks.start_after(source, day, now, lookback)):
            if checks.is_per_run_file(source, obj["Key"]):
                t = obj["LastModified"].astimezone(timezone.utc)
                newest = t if newest is None or t > newest else newest
    return newest


def file_times(source: checks.Source, start: datetime, end: datetime) -> list[datetime]:
    """Write times of the per-run files of a source in [start, end) (date folders are local)."""
    first = start.astimezone(checks.OSLO).date()
    last = end.astimezone(checks.OSLO).date()
    times, day = [], first
    while day <= last:
        for obj in _keys(f"{config.PARQUET_PATH}/{source.folder}/{day.isoformat()}/{source.name_prefix}"):
            t = obj["LastModified"].astimezone(timezone.utc)
            if checks.is_per_run_file(source, obj["Key"]) and start <= t < end:
                times.append(t)
        day += timedelta(days=1)
    return sorted(times)


_DAY_FOLDER = re.compile(r"/(\d{4}-\d{2}-\d{2})/$")


def day_folders(folder: str) -> list[str]:
    """Local dates (YYYY-MM-DD) that have a date folder, i.e. at least one file, under a collector's folder."""
    days = []
    for page in client("s3").get_paginator("list_objects_v2").paginate(
            Bucket=config.BUCKET, Prefix=f"{config.PARQUET_PATH}/{folder}/", Delimiter="/"):
        days += [m.group(1) for p in page.get("CommonPrefixes", []) if (m := _DAY_FOLDER.search(p["Prefix"]))]
    return sorted(days)


# ---- call statistics the collectors log (CALLSTATS lines), via CloudWatch Logs Insights ----

CALLS_QUERY = """
filter ispresent(CallsOk)
| stats sum(CallsOk) as ok, sum(CallsEmpty) as empty, sum(CallsFailed) as failed, sum(CallsSkipped) as skipped,
        sum(Retries) as retries, avg(LatencyMsP95) as p95_ms by Source
"""


def call_stats(log_group: str, start: datetime, end: datetime, timeout_s: float = 60) -> list[dict]:
    logs = client("logs")
    qid = logs.start_query(logGroupNames=[log_group], startTime=int(start.timestamp()), endTime=int(end.timestamp()),
                           queryString=CALLS_QUERY)["queryId"]
    deadline = time.monotonic() + timeout_s
    while True:
        out = logs.get_query_results(queryId=qid)
        if out["status"] in ("Complete", "Failed", "Cancelled", "Timeout"):
            break
        if time.monotonic() > deadline:
            logs.stop_query(queryId=qid)
            raise TimeoutError("the CloudWatch Logs query did not finish in time")
        time.sleep(1)
    if out["status"] != "Complete":
        raise RuntimeError(f"CloudWatch Logs query {out['status']}")
    rows = []
    for row in out["results"]:
        r = {f["field"]: f["value"] for f in row if f["field"] != "@ptr"}
        ok, empty, failed = (int(float(r.get(k) or 0)) for k in ("ok", "empty", "failed"))
        attempts = ok + empty + failed
        rows.append({"feed": r.get("Source"), "ok": ok, "empty": empty, "failed": failed,
                     "skipped": int(float(r.get("skipped") or 0)), "retries": int(float(r.get("retries") or 0)),
                     "failed_share": failed / attempts if attempts else None,
                     "latency_p95_ms": round(float(r["p95_ms"])) if r.get("p95_ms") else None})
    return rows
