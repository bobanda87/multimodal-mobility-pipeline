from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from .. import cities, indicators as ind
from ..deps import retry_once_on_missing_file

router = APIRouter(tags=["indicators"])

Bucket = Literal["minute", "15min", "hour", "day"]


def _range(start: datetime | None, end: datetime | None, default: timedelta) -> tuple[datetime, datetime]:
    utc = lambda t: t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)
    end = utc(end) if end else datetime.now(timezone.utc).replace(second=0, microsecond=0)
    return (utc(start) if start else end - default), end


def _errors(fn):
    try:
        return fn()
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e.args[0]))
    except ind.RangeError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/indicators")
def list_indicators():
    """Indicators, cities and time buckets the indicator and zone endpoints accept."""
    return {"indicators": [{"id": i.id, "description": i.description, "unit": i.unit, "zones": i.zones,
                            "cities": ["oslo"] if i.oslo_only else list(cities.CITIES)} for i in ind.INDICATORS.values()],
            "cities": {k: {"name": c["name"], "operator": c["operator"], "airport": c["airport"]} for k, c in cities.CITIES.items()},
            "buckets": list(ind.BUCKET_SECONDS)}


@router.get("/availability")
def availability():
    """
    The local dates (Europe/Oslo) on which data was collected, per collector folder, and for each day the indicators
    that can have values on it: the days a client can choose a period from once collection has stopped. A day is listed
    when its folder holds at least one file, so a day can still be partly covered (GET /sources/{id}/health tells how
    well). Cached for 10 minutes.
    """
    return ind.availability()


@router.get("/indicators/{indicator}")
@retry_once_on_missing_file
def indicator_series(
    indicator: str,
    city: str = Query("oslo", description="oslo, bergen, trondheim, stavanger, kristiansand or tromso"),
    start: datetime | None = Query(None, description="ISO 8601, inclusive; default: 1 h before end"),
    end: datetime | None = Query(None, description="ISO 8601, exclusive; default: now"),
    bucket: Bucket = Query("minute"),
):
    """
    Values of one indicator per time bucket (minute by default) for a city and period. Public transport indicators
    cover at most 24 h per request, the others 31 days. See GET /indicators for the list.
    """
    start, end = _range(start, end, timedelta(hours=1))
    values = _errors(lambda: ind.series(indicator, city, start, end, bucket))
    i = ind.INDICATORS[indicator]
    return {"indicator": indicator, "description": i.description, "unit": i.unit, "city": city, "bucket": bucket,
            "start": start.isoformat(), "end": end.isoformat(), "values": values}


@router.get("/zones/{indicator}")
@retry_once_on_missing_file
def indicator_zones(
    indicator: str,
    city: str = Query("oslo"),
    start: datetime | None = Query(None, description="ISO 8601, inclusive; default: 24 h before end"),
    end: datetime | None = Query(None, description="ISO 8601, exclusive; default: now"),
):
    """
    Indicator per 1 km zone over the period, as a GeoJSON FeatureCollection (polygons of the grid cells).
    Public transport: zones with at least 15 stops (as in the paper); bikes: cells with a station.
    """
    start, end = _range(start, end, timedelta(hours=24))
    zs = _errors(lambda: ind.zones(indicator, city, start, end))
    return {"type": "FeatureCollection",
            "properties": {"indicator": indicator, "unit": ind.INDICATORS[indicator].unit, "city": city,
                           "start": start.isoformat(), "end": end.isoformat(), "cell_km": cities.CELL_KM},
            "features": [{"type": "Feature", "id": z["zone_id"],
                          "geometry": {"type": "Polygon", "coordinates": cities.cell_polygon(city, z["cx"], z["cy"])},
                          "properties": {k: v for k, v in z.items() if k != "centroid"} | {"centroid_lat": z["centroid"][0],
                                                                                              "centroid_lon": z["centroid"][1]}}
                         for z in zs]}
