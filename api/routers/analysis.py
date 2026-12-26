"""
Analysis on demand. Each POST creates a job and returns it at once (202); GET /api/v1/jobs/{id} gives its state and,
when done, its result. With ?wait=true the analysis runs within the request and the finished job is returned (200).
Public transport indicators may cover up to 7 days in a job.
"""
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from .. import cities, config, indicators as ind, jobs, spatial, stats

router = APIRouter(prefix="/analysis", tags=["analysis"])

Bucket = Literal["minute", "15min", "hour", "day"]


def _t(s: str) -> datetime:
    t = datetime.fromisoformat(s)
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


class Period(BaseModel):
    start: datetime = Field(..., description="ISO 8601, inclusive (naive = UTC)")
    end: datetime = Field(..., description="ISO 8601, exclusive")


class PeakRatio(Period):
    indicator: str = Field("transit_activity", description="any indicator of GET /indicators")
    city: str = "oslo"
    bucket: Bucket = Field("minute", description="the paper uses minute values")


class SeriesRef(BaseModel):
    indicator: str
    city: str = "oslo"


class Correlation(Period):
    series: list[SeriesRef] = Field(..., min_length=2, max_length=6, description="indicators (each in a city) to correlate pairwise")
    bucket: Bucket = "15min"
    lag_buckets: int = Field(0, ge=-96, le=96, description="pairs (a, b): a at t against b at t + lag")


class Spatial(Period):
    indicator: Literal["transit_activity", "transit_delay", "peak_ratio"] = "transit_delay"
    cities: list[str] | None = Field(None, description="default: all six cities")
    permutations: int = Field(999, ge=99, le=9999)
    alpha: float = Field(0.05, gt=0, lt=1)


# ---- the analyses (request dict -> result dict; run in a job) ----

def run_peak_ratio(req: dict) -> dict:
    start, end = _t(req["start"]), _t(req["end"])
    pts = ind.series(req["indicator"], req["city"], start, end, req["bucket"], max_siri_hours=config.MAX_JOB_SIRI_HOURS)
    res = stats.peak_ratio([(_t(p["ts"]), p["value"]) for p in pts])
    return {**req, **res, "peak_definition": f"Mon-Fri, local hours {list(cities.PEAK_HOURS)} (Europe/Oslo)"}


def run_correlation(req: dict) -> dict:
    start, end = _t(req["start"]), _t(req["end"])
    lag = int(req.get("lag_buckets", 0))
    data = {}
    for s in req["series"]:
        name = f"{s['indicator']}@{s['city']}"
        data[name] = {p["ts"]: p["value"] for p in ind.series(s["indicator"], s["city"], start, end, req["bucket"],
                                                                max_siri_hours=config.MAX_JOB_SIRI_HOURS)}
    sec = ind.BUCKET_SECONDS[req["bucket"]]  # a full grid of buckets, so a lag of k buckets is k x bucket in time
    stamps = [datetime.fromtimestamp(b, timezone.utc).isoformat()
              for b in range(int(start.timestamp()) // sec * sec, int(end.timestamp()), sec)]
    names = list(data)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x = [data[a].get(stamps[k]) for k in range(len(stamps)) if 0 <= k + lag < len(stamps)]
            y = [data[b].get(stamps[k + lag]) for k in range(len(stamps)) if 0 <= k + lag < len(stamps)]
            r = stats.pearson([float("nan") if v is None else v for v in x], [float("nan") if v is None else v for v in y])
            pairs.append({"a": a, "b": b, "lag_buckets": lag, **r})
    return {**req, "pairs": pairs, "note": "Pearson r on raw values; p and the interval assume independent buckets, "
            "so with autocorrelated series they are too optimistic"}


def run_spatial(req: dict) -> dict:
    start, end = _t(req["start"]), _t(req["end"])
    out = []
    for city in req.get("cities") or list(cities.CITIES):
        if req["indicator"] == "peak_ratio":
            zs = ind.zones_peak_ratio(city, start, end)
        else:
            zs = ind.zones(req["indicator"], city, start, end, max_siri_hours=config.MAX_JOB_SIRI_HOURS)
        zs = [z for z in zs if z["value"] is not None]
        if len(zs) < 8:
            out.append({"city": city, "n_zones": len(zs), "note": "fewer than 8 zones with a value"})
            continue
        nb = spatial.queen_neighbours([(z["cx"], z["cy"]) for z in zs], [tuple(z["centroid"]) for z in zs])
        try:
            m = spatial.moran([z["value"] for z in zs], nb, permutations=req["permutations"], alpha=req["alpha"])
        except ValueError as e:
            out.append({"city": city, "n_zones": len(zs), "note": str(e)})
            continue
        local = [{"zone_id": z["zone_id"], "value": z["value"], **l} for z, l in zip(zs, m.pop("local"))]
        out.append({"city": city, **m, "clusters": {k: sum(1 for l in local if l["cluster"] == k) for k in ("HH", "LL", "HL", "LH")},
                    "local": local})
    return {**req, "cities": out}


jobs.RUNNERS.update({"analysis.peak_ratio": run_peak_ratio, "analysis.correlation": run_correlation,
                     "analysis.spatial": run_spatial})


def _validate(indicator: str, city: str, start: datetime, end: datetime) -> None:
    try:
        ind.check(indicator, city, start, end, max_siri_hours=config.MAX_JOB_SIRI_HOURS)
    except KeyError as e:
        raise HTTPException(status_code=422, detail=str(e.args[0]))
    except ind.RangeError as e:
        raise HTTPException(status_code=422, detail=str(e))


def _submit(kind: str, body: BaseModel, wait: bool, response: Response) -> dict:
    job = jobs.create(kind, body.model_dump(mode="json"))
    if wait:
        return jobs.public(jobs.execute(job["id"]))
    jobs.dispatch(job)
    response.status_code = 202
    return jobs.public(job)


@router.post("/peak-ratio", status_code=200)
def peak_ratio(body: PeakRatio, response: Response, wait: bool = Query(False, description="run within the request")):
    """Ratio of the mean indicator value in the peak (Mon-Fri 07-10 and 15-18 local) to the rest of the period."""
    _validate(body.indicator, body.city, _t(body.start.isoformat()), _t(body.end.isoformat()))
    return _submit("analysis.peak_ratio", body, wait, response)


@router.post("/correlation", status_code=200)
def correlation(body: Correlation, response: Response, wait: bool = Query(False, description="run within the request")):
    """Pearson correlation between every pair of the chosen indicators, on aligned time buckets (optionally lagged)."""
    for s in body.series:
        _validate(s.indicator, s.city, _t(body.start.isoformat()), _t(body.end.isoformat()))
    return _submit("analysis.correlation", body, wait, response)


@router.post("/spatial", status_code=200)
def spatial_autocorrelation(body: Spatial, response: Response, wait: bool = Query(False, description="run within the request")):
    """
    Global and local Moran's I per city on the 1 km zones (queen contiguity, row-standardised, permutation p-values),
    for transit activity, transit delay or the peak / off-peak activity ratio of each zone.
    """
    for city in body.cities or list(cities.CITIES):
        _validate("transit_activity", city, _t(body.start.isoformat()), _t(body.end.isoformat()))
    return _submit("analysis.spatial", body, wait, response)
