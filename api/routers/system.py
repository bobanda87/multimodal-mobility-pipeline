"""
System endpoints: health, sources and their reliability, collector state, normalization runs, job state.

The collectors run only on their schedules (EventBridge Scheduler -> Lambda, defined in the collectors stack); the
API reports their state and does not start, stop or reconfigure them.
"""
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from monitor import checks, gap_report

from .. import aws, config, db, files as s3_files, jobs, registry

public_router = APIRouter(tags=["system"])
read_router = APIRouter(tags=["system"])
normalization_router = APIRouter(tags=["normalization"])

NORMALIZABLE = ("avinor", "oslobysykkel", "vegvesen", "vegvesen_travel_times", "vegvesen_traffic_situations")
MAX_REPROCESS_DAYS = 7


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(t: datetime) -> datetime:
    """Naive values are UTC."""
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


@public_router.get("/health")
def health():
    """Basic check that the service answers; needs no key."""
    return {"status": "ok", "version": config.VERSION, "time": _now().isoformat()}


# ---- sources ----

def _source_view(sid: str) -> dict:
    s = registry.SOURCES[sid]
    return {"id": sid, "description": registry.SOURCE_DESCRIPTIONS.get(sid, ""), "collector": registry.COLLECTOR_OF_SOURCE.get(sid),
            "s3_prefix": f"{config.PARQUET_PATH}/{s.folder}/<local date>/{s.name_prefix}", "cadence_s": s.cadence_s,
            "stale_after_s": s.stale_after_s, "health": f"{config.API_PREFIX}/sources/{sid}/health"}


@read_router.get("/sources")
def sources():
    """The collected sources and their configuration: S3 location, collection cadence, freshness limit, collector."""
    return [_source_view(sid) for sid in registry.SOURCES]


@read_router.get("/sources/{source_id}/health")
def source_health(
    source_id: str,
    start: datetime | None = Query(None, description="ISO 8601, inclusive; default: 24 h before end"),
    end: datetime | None = Query(None, description="ISO 8601, exclusive; default: now"),
    calls: bool = Query(False, description="also the calls to the outside source (CloudWatch Logs; a few seconds more)"),
):
    """
    Reliability of one source over a period, from the time each file reached S3 (for SIRI: the fetch time of each
    pass, read from the data, since its per-pass files are merged hourly): files, expected files, coverage,
    gaps (spacing over 2.5 x cadence + 30 s), the longest gap, and whether the source is fresh now.
    With calls=true also the successful, empty and failed calls the collector logged.
    """
    if source_id not in registry.SOURCES:
        raise HTTPException(status_code=404, detail=f"unknown source; known: {', '.join(registry.SOURCES)}")
    end = _utc(end) if end else _now()
    start = _utc(start) if start else end - timedelta(hours=24)
    if end <= start:
        raise HTTPException(status_code=422, detail="end must be after start")
    if end - start > timedelta(days=config.MAX_HEALTH_DAYS):
        raise HTTPException(status_code=422, detail=f"range is limited to {config.MAX_HEALTH_DAYS} days")
    source = registry.SOURCES[source_id]
    now = _now()
    if source.folder == "entur_siri_national":
        # the per-pass files are merged into hourly files after the hour, so the passes are read from the data
        fs = s3_files.siri_national_files("journeys", start, end)
        rows = db.query("SELECT DISTINCT fetched_at FROM read_parquet(?, union_by_name = true) WHERE fetched_at >= ? AND fetched_at < ?",
                        [fs, int(start.timestamp()), int(end.timestamp())]) if fs else []
        times = sorted(datetime.fromtimestamp(r["fetched_at"], timezone.utc) for r in rows)
    else:
        times = aws.file_times(source, start, end)
    r = gap_report.report(times, source, factor=2.5)
    state = checks.evaluate(source, aws.newest_file(source, now), now)
    out = {"source": source_id, "start": start.isoformat(), "end": end.isoformat(),
           "now": {"status": state["status"], "newest_file": state["newest"], "age_s": state["age_s"], "limit_s": state["limit_s"]},
           "files": r["files"], "expected_files": r["expected"], "coverage": r["coverage"], "gaps": len(r["gaps"]),
           "gap_total_s": r.get("gap_total_s", 0), "longest_gap_s": r.get("longest_s", 0),
           "gap_list": [{"start": a.isoformat(), "end": b.isoformat(), "seconds": s} for a, b, s in r["gaps"][:200]]}
    if calls:
        c = registry.COLLECTORS[registry.COLLECTOR_OF_SOURCE[source_id]]
        try:
            out["calls"] = aws.call_stats(aws.physical_id(config.COLLECTORS_STACK, c.log_group), start, end)
        except Exception as e:
            out["calls_error"] = f"{type(e).__name__}: {e}"
    return out


# ---- collectors ----

def _collector_view(c: registry.Collector, now: datetime) -> dict:
    view = {"id": c.id, "description": c.description, "trigger": "automatic (schedule)", "sources": []}
    try:
        sched = aws.get_schedule(aws.physical_id(config.COLLECTORS_STACK, c.schedule))
        view["schedule"] = {"name": sched["Name"], "state": sched["State"], "expression": sched["ScheduleExpression"]}
        fn = aws.function_configuration(aws.physical_id(config.COLLECTORS_STACK, c.function))
        view["function"] = {"name": fn["FunctionName"], "memory_mb": fn["MemorySize"], "timeout_s": fn["Timeout"],
                            "last_modified": fn["LastModified"]}
    except Exception as e:
        view["error"] = f"{type(e).__name__}: {e}"
    for sid in c.sources:
        try:
            st = checks.evaluate(registry.SOURCES[sid], aws.newest_file(registry.SOURCES[sid], now), now)
            view["sources"].append({"id": sid, "status": st["status"], "newest_file": st["newest"], "age_s": st["age_s"]})
        except Exception as e:
            view["sources"].append({"id": sid, "error": f"{type(e).__name__}: {e}"})
    return view


@read_router.get("/collectors")
def collectors():
    """State of every collector: its schedule (on/off, interval), function, and how fresh its data is (read only)."""
    now = _now()
    with ThreadPoolExecutor(max_workers=5) as pool:
        return list(pool.map(lambda c: _collector_view(c, now), registry.COLLECTORS.values()))


# ---- normalization ----

class NormalizationRun(BaseModel):
    mode: Literal["incremental", "reprocess"] = Field("incremental", description="incremental: normalize the raw files "
                                                       "that arrived since the watermark, now; reprocess: rebuild the "
                                                       "normalized files of one source for a range of raw (local) dates")
    source: str | None = Field(None, description=f"reprocess only: one of {', '.join(NORMALIZABLE)}")
    start_date: date | None = Field(None, description="reprocess only: first raw (local) date")
    end_date: date | None = Field(None, description="reprocess only: last raw (local) date, inclusive (default start_date)")


@normalization_router.post("/normalization/runs", status_code=202)
def normalization_run(body: NormalizationRun):
    """Start the normalization now, or a reprocessing of chosen days; returns a job (GET /jobs/{id})."""
    request = {"mode": body.mode}
    if body.mode == "reprocess":
        if body.source not in NORMALIZABLE:
            raise HTTPException(status_code=422, detail=f"source must be one of {', '.join(NORMALIZABLE)}")
        if body.start_date is None:
            raise HTTPException(status_code=422, detail="start_date is required for reprocess")
        last = body.end_date or body.start_date
        if last < body.start_date or (last - body.start_date).days + 1 > MAX_REPROCESS_DAYS:
            raise HTTPException(status_code=422, detail=f"end_date must be on or after start_date, at most {MAX_REPROCESS_DAYS} days")
        if last >= datetime.now(checks.OSLO).date():
            raise HTTPException(status_code=422, detail="only closed days can be reprocessed (today is still being collected)")
        request.update(source=body.source, days=[(body.start_date + timedelta(days=i)).isoformat()
                                                 for i in range((last - body.start_date).days + 1)])
    job = jobs.create("normalization", request, runner="normalizer")
    try:
        aws.invoke_async(aws.physical_id(config.NORMALIZER_STACK, "NormalizeFunction"),
                         {"phd_job": job["id"], "jobs_prefix": config.JOBS_PREFIX})
    except Exception as e:
        job.update(status="failed", error=f"could not start the normalizer: {type(e).__name__}: {e}", finished_at=jobs.now_iso())
        jobs.store.put(job)
        raise HTTPException(status_code=502, detail=job["error"])
    return jobs.public(job)


# ---- jobs ----

_JOB_ID = re.compile(r"^[0-9a-f]{32}$")


@read_router.get("/jobs/{job_id}")
def job(job_id: str):
    """State of an analysis or normalization job and, when it is done, its result."""
    j = jobs.get(job_id) if _JOB_ID.match(job_id) else None
    if j is None:
        raise HTTPException(status_code=404, detail="unknown job")
    return jobs.public(j)
