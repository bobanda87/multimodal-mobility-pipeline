"""
Indicators per time bucket and city, and per 1 km zone, computed from the collected data on S3.

  transit_activity   stop passes of the city's main operator (recorded SIRI calls; each stop of each journey once),
                     by actual arrival time; stops inside the city box
  transit_delay      mean realised arrival delay of those passes, seconds (delays outside -30 min .. 3 h are data errors)
  bikes_available    bikes available at all Oslo Bysykkel stations (Oslo only)
  docks_available    free docks at all Oslo Bysykkel stations (Oslo only)
  air_temperature    mean over the Vegvesen weather stations inside the city box, deg C
  road_temperature   the same for the road surface temperature, deg C
  precipitation      mean precipitation intensity at those stations, mm/h
  travel_time_ratio  measured travel time / free-flow travel time, mean over the monitored road segments in the box
  flight_delay       mean delay of the flights of the city's airport, minutes, by scheduled time

Time buckets are UTC and aligned on the epoch: minute, 15min, hour, day. Each point is
{"ts": bucket start, "value", "n": observations behind it}; buckets without data are left out, except for
transit_activity, where they are 0.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from . import aws, cities, config, db, files as s3_files

BUCKET_SECONDS = {"minute": 60, "15min": 900, "hour": 3600, "day": 86400}
DELAY_RANGE_S = (-1800, 10800)  # = prediction.build_dataset.DELAY_RANGE_S


@dataclass(frozen=True)
class Indicator:
    id: str
    description: str
    unit: str
    source: str                # siri | bikes | weather | traffic | flights
    zones: bool = False        # available per 1 km zone (GET /zones/{indicator})
    oslo_only: bool = False


INDICATORS = {i.id: i for i in [
    Indicator("transit_activity", "Stop passes of the city's main operator (recorded SIRI calls)", "passes", "siri", zones=True),
    Indicator("transit_delay", "Mean realised arrival delay of those passes", "s", "siri", zones=True),
    Indicator("bikes_available", "Bikes available at all Oslo Bysykkel stations", "bikes", "bikes", zones=True, oslo_only=True),
    Indicator("docks_available", "Free docks at all Oslo Bysykkel stations", "docks", "bikes", zones=True, oslo_only=True),
    Indicator("air_temperature", "Mean air temperature at the Vegvesen weather stations in the city", "degC", "weather"),
    Indicator("road_temperature", "Mean road surface temperature at the Vegvesen weather stations in the city", "degC", "weather"),
    Indicator("precipitation", "Mean precipitation intensity at the Vegvesen weather stations in the city", "mm/h", "weather"),
    Indicator("travel_time_ratio", "Measured / free-flow travel time on the monitored road segments in the city", "ratio", "traffic"),
    Indicator("flight_delay", "Mean delay of the flights of the city's airport, by scheduled time", "min", "flights"),
]}


class RangeError(ValueError):
    pass


# The collector folder whose date folders say on which days an indicator has data (the normalized files are made
# from these raw files; listing the raw date folders costs one request per folder)
SOURCE_FOLDER = {"siri": "entur_siri_national", "bikes": "oslobysykkel", "weather": "vegvesen", "traffic": "vegvesen",
                 "flights": "avinor"}
AVAILABILITY_TTL_S = 600
_availability: dict = {"at": 0.0, "value": None}


def availability() -> dict:
    """Local dates (Europe/Oslo) with collected data, per collector folder and per day with its indicators; cached."""
    if _availability["value"] is None or time.monotonic() - _availability["at"] > AVAILABILITY_TTL_S:
        folders = sorted(set(SOURCE_FOLDER.values()))
        with ThreadPoolExecutor(max_workers=len(folders)) as pool:
            listed = dict(zip(folders, pool.map(aws.day_folders, folders)))
        days = sorted({d for ds in listed.values() for d in ds})
        have = {f: set(ds) for f, ds in listed.items()}
        _availability["value"] = {
            "timezone": "Europe/Oslo", "first_day": days[0] if days else None, "last_day": days[-1] if days else None,
            "folders": listed, "indicator_folder": {i.id: SOURCE_FOLDER[i.source] for i in INDICATORS.values()},
            "days": [{"date": d, "folders": [f for f in folders if d in have[f]],
                      "indicators": [i.id for i in INDICATORS.values() if d in have[SOURCE_FOLDER[i.source]]]} for d in days]}
        _availability["at"] = time.monotonic()
    return _availability["value"]


def check(indicator: str, city: str, start: datetime, end: datetime, max_siri_hours: int = config.MAX_SIRI_HOURS) -> Indicator:
    if indicator not in INDICATORS:
        raise KeyError(f"unknown indicator {indicator!r}; known: {', '.join(INDICATORS)}")
    if city not in cities.CITIES:
        raise KeyError(f"unknown city {city!r}; known: {', '.join(cities.CITIES)}")
    ind = INDICATORS[indicator]
    if ind.oslo_only and city != "oslo":
        raise KeyError(f"{indicator} exists only for oslo (Oslo Bysykkel)")
    if end <= start:
        raise RangeError("end must be after start")
    if ind.source == "siri" and end - start > timedelta(hours=max_siri_hours):
        raise RangeError(f"{indicator} is limited to {max_siri_hours} hours per request")
    if end - start > timedelta(days=config.MAX_RANGE_DAYS):
        raise RangeError(f"range is limited to {config.MAX_RANGE_DAYS} days")
    return ind


def _ref(name: str) -> str:
    return f"{config.REFERENCE_DIR}/{name}.parquet"


def _b(expr_epoch: str, seconds: int) -> str:
    return f"(floor(({expr_epoch}) / {seconds}) * {seconds})::BIGINT"


# ---- one row per observation unit, with its position: the building blocks of series and zones ----

def _siri_passes(city: str, start: datetime, end: datetime) -> tuple[str, list]:
    files = s3_files.siri_national_files("calls", start - timedelta(minutes=30), end + timedelta(hours=1))
    if not files:
        return "", []
    sql = f"""
        WITH stops AS (SELECT stop_id, lat, lon FROM read_parquet('{_ref('stops')}') WHERE {cities.in_box_sql(city, 'lat', 'lon')}),
        passes AS (
            SELECT trip_id, data_frame_ref, "order", any_value(stop_point_ref) AS stop,
                   arg_max(arrival_delay_s, fetched_at) AS delay, arg_max(actual_arrival, fetched_at) AS t
            FROM read_parquet(?, union_by_name = true)
            WHERE call_type = 'recorded' AND actual_arrival IS NOT NULL AND datasource = ?
              AND actual_arrival >= ? AND actual_arrival < ?
            GROUP BY trip_id, data_frame_ref, "order")
        SELECT p.t AS t, s.lat, s.lon, s.stop_id AS unit,
               CASE WHEN p.delay BETWEEN {DELAY_RANGE_S[0]} AND {DELAY_RANGE_S[1]} THEN p.delay END AS delay
        FROM passes p JOIN stops s ON s.stop_id = p.stop"""
    return sql, [files, cities.CITIES[city]["operator"], int(start.timestamp()), int(end.timestamp())]


def _bikes(start: datetime, end: datetime) -> tuple[str, list]:
    files = s3_files.normalized_files("oslobysykkel", start, end)
    if not files:
        return "", []
    # one value per station and minute (snapshots every 15 s); timestamps are stored without zone, in UTC
    sql = f"""
        SELECT {_b('epoch(timestamp)', 60)} AS t, location AS unit, avg(num_bikes_available) AS bikes,
               avg(num_docks_available) AS docks, any_value(b.lat) AS lat, any_value(b.lon) AS lon
        FROM read_parquet(?, union_by_name = true) r
        LEFT JOIN read_parquet('{_ref('bike_stations')}') b ON b.station_id = r.location
        WHERE timestamp >= ? AND timestamp < ?
        GROUP BY 1, 2"""
    return sql, [files, start.replace(tzinfo=None), end.replace(tzinfo=None)]


def _weather(city: str, start: datetime, end: datetime) -> tuple[str, list]:
    files = s3_files.normalized_files("vegvesen", start, end)
    if not files:
        return "", []
    sql = f"""
        SELECT epoch(r.timestamp) AS t, r.location AS unit, r.air_temperature, r.road_temperature,
               r.precipitation_intensity AS precipitation
        FROM read_parquet(?, union_by_name = true) r
        JOIN read_parquet('{_ref('weather_sites')}') w ON w.site_id = r.location
        WHERE {cities.in_box_sql(city, 'w.lat', 'w.lon')} AND r.timestamp >= ? AND r.timestamp < ?"""
    return sql, [files, start, end]


def _traffic(city: str, start: datetime, end: datetime) -> tuple[str, list]:
    files = s3_files.normalized_files("vegvesen_travel_times", start, end)
    if not files:
        return "", []
    sql = f"""
        WITH seg AS (SELECT location_id FROM read_parquet('{_ref('traffic_vertices')}')
                     GROUP BY location_id HAVING {cities.in_box_sql(city, 'avg(lat)', 'avg(lon)')}),
        obs AS (SELECT location_id, epoch(period_end) AS t, max(travel_time_sec) AS tt, max(free_flow_travel_time_sec) AS ff
                FROM read_parquet(?, union_by_name = true)
                WHERE period_end >= ? AND period_end < ? AND location_id IN (SELECT location_id FROM seg)
                GROUP BY 1, 2)
        SELECT t, location_id AS unit, tt / ff AS ratio FROM obs WHERE ff > 0 AND tt > 0"""
    return sql, [files, start, end]


def _flights(city: str, start: datetime, end: datetime) -> tuple[str, list]:
    files = s3_files.normalized_files("avinor", start - timedelta(days=1), end + timedelta(days=1))
    if not files:
        return "", []
    # schedule_time is an ISO string (UTC); a flight is counted once, with its latest status
    sql = """
        SELECT epoch(try_cast(schedule_time AS TIMESTAMPTZ)) AS t, flight_id AS unit, arg_max(delay_minutes, status_time) AS delay
        FROM read_parquet(?, union_by_name = true)
        WHERE airport = ? AND try_cast(schedule_time AS TIMESTAMPTZ) >= ? AND try_cast(schedule_time AS TIMESTAMPTZ) < ?
        GROUP BY flight_id, schedule_time"""
    return sql, [files, cities.CITIES[city]["airport"], start, end]


def series(indicator: str, city: str, start: datetime, end: datetime, bucket: str = "minute",
           max_siri_hours: int = config.MAX_SIRI_HOURS) -> list[dict]:
    ind = check(indicator, city, start, end, max_siri_hours)
    sec = BUCKET_SECONDS[bucket]
    if ind.source == "siri":
        sql, params = _siri_passes(city, start, end)
        value = "count(*)" if indicator == "transit_activity" else "avg(delay)"
        n = "count(*)" if indicator == "transit_activity" else "count(delay)"
    elif ind.source == "bikes":
        sql, params = _bikes(start, end)
        col = "bikes" if indicator == "bikes_available" else "docks"
        # city total per minute, then the mean of those totals over the bucket
        sql, value, n = f"SELECT t, sum({col}) AS v FROM ({sql}) GROUP BY t", "avg(v)", "count(*)"
    elif ind.source == "weather":
        sql, params = _weather(city, start, end)
        value, n = f"avg({indicator})", f"count({indicator})"
    elif ind.source == "traffic":
        sql, params = _traffic(city, start, end)
        value, n = "avg(ratio)", "count(ratio)"
    else:
        sql, params = _flights(city, start, end)
        value, n = "avg(delay)", "count(delay)"
    if not sql:
        rows = []
    else:
        rows = db.query(f"SELECT {_b('t', sec)} AS b, {value} AS value, {n} AS n FROM ({sql}) GROUP BY 1 ORDER BY 1", params)
    points = {r["b"]: {"value": None if r["value"] is None else float(r["value"]), "n": int(r["n"])} for r in rows}
    if indicator == "transit_activity":  # a bucket without passes is a zero, not a gap
        first = int(start.timestamp()) // sec * sec
        points = {b: points.get(b, {"value": 0.0, "n": 0}) for b in range(first, int(end.timestamp()), sec)}
    return [{"ts": datetime.fromtimestamp(b, timezone.utc).isoformat(), **p} for b, p in sorted(points.items())]


def zones(indicator: str, city: str, start: datetime, end: datetime, max_siri_hours: int = config.MAX_SIRI_HOURS) -> list[dict]:
    """
    Indicator per 1 km zone over the whole period. Public transport: zones = cells with at least 15 stops (as in the
    paper), value = passes or mean delay. Bikes: cells with at least one station, value = mean bikes (docks) per minute.
    """
    ind = check(indicator, city, start, end, max_siri_hours)
    if not ind.zones:
        raise KeyError(f"{indicator} has no zone values; zone indicators: {', '.join(i for i, x in INDICATORS.items() if x.zones)}")
    if ind.source == "siri":
        cx, cy = cities.cell_sql(city, "lat", "lon")
        cells = db.query(f"""
            SELECT {cx} AS cx, {cy} AS cy, count(*) AS n_stops, avg(lat) AS lat, avg(lon) AS lon
            FROM read_parquet('{_ref('stops')}') WHERE {cities.in_box_sql(city, 'lat', 'lon')}
            GROUP BY 1, 2 HAVING count(*) >= {cities.MIN_STOPS_PER_CELL}""")
        sql, params = _siri_passes(city, start, end)
        value = "count(*)" if indicator == "transit_activity" else "avg(delay)"
        n = "count(*)" if indicator == "transit_activity" else "count(delay)"
        agg = db.query(f"SELECT {cx} AS cx, {cy} AS cy, {value} AS value, {n} AS n FROM ({sql}) GROUP BY 1, 2", params) if sql else []
        default = {"value": 0.0, "n": 0} if indicator == "transit_activity" else {"value": None, "n": 0}
    else:
        cx, cy = cities.cell_sql(city, "lat", "lon")
        cells = db.query(f"""
            SELECT {cx} AS cx, {cy} AS cy, count(*) AS n_stops, avg(lat) AS lat, avg(lon) AS lon
            FROM read_parquet('{_ref('bike_stations')}') WHERE {cities.in_box_sql(city, 'lat', 'lon')} GROUP BY 1, 2""")
        sql, params = _bikes(start, end)
        col = "bikes" if indicator == "bikes_available" else "docks"
        agg = db.query(f"""SELECT cx, cy, avg(v) AS value, count(*) AS n FROM (
                              SELECT {cx} AS cx, {cy} AS cy, t, sum({col}) AS v FROM ({sql}) WHERE lat IS NOT NULL GROUP BY 1, 2, 3)
                           GROUP BY 1, 2""", params) if sql else []
        default = {"value": None, "n": 0}
    by_cell = {(r["cx"], r["cy"]): r for r in agg}
    out = []
    for c in cells:
        a = by_cell.get((c["cx"], c["cy"]))
        v = default if a is None else {"value": None if a["value"] is None else float(a["value"]), "n": int(a["n"])}
        out.append({"zone_id": cities.zone_id(city, c["cx"], c["cy"]), "cx": c["cx"], "cy": c["cy"],
                    "n_units": int(c["n_stops"]), "centroid": [float(c["lat"]), float(c["lon"])], **v})
    return sorted(out, key=lambda z: (z["cx"], z["cy"]))


def zones_peak_ratio(city: str, start: datetime, end: datetime, max_siri_hours: int = config.MAX_JOB_SIRI_HOURS) -> list[dict]:
    """Peak / off-peak ratio of transit activity per zone (as in the paper: per-minute passes, weekday peak hours)."""
    check("transit_activity", city, start, end, max_siri_hours)
    cx, cy = cities.cell_sql(city, "lat", "lon")
    cells = db.query(f"""
        SELECT {cx} AS cx, {cy} AS cy, count(*) AS n_stops, avg(lat) AS lat, avg(lon) AS lon
        FROM read_parquet('{_ref('stops')}') WHERE {cities.in_box_sql(city, 'lat', 'lon')}
        GROUP BY 1, 2 HAVING count(*) >= {cities.MIN_STOPS_PER_CELL}""")
    sql, params = _siri_passes(city, start, end)
    peak_hours = ", ".join(str(h) for h in cities.PEAK_HOURS)
    is_peak = (f"(isodow(timezone('Europe/Oslo', to_timestamp(m))) <= 5 AND "
               f"extract(hour FROM timezone('Europe/Oslo', to_timestamp(m))) IN ({peak_hours}))")
    rows = db.query(f"""
        WITH per_min AS (SELECT {cx} AS cx, {cy} AS cy, {_b('t', 60)} AS m, count(*) AS a FROM ({sql}) GROUP BY 1, 2, 3)
        SELECT cx, cy, avg(a) FILTER (WHERE {is_peak}) AS mean_peak, avg(a) FILTER (WHERE NOT {is_peak}) AS mean_offpeak,
               count(*) FILTER (WHERE {is_peak}) AS n_peak, count(*) FILTER (WHERE NOT {is_peak}) AS n_offpeak
        FROM per_min GROUP BY 1, 2""", params) if sql else []
    by_cell = {(r["cx"], r["cy"]): r for r in rows}
    out = []
    for c in cells:
        r = by_cell.get((c["cx"], c["cy"]))
        ratio = r["mean_peak"] / r["mean_offpeak"] if r and r["mean_peak"] is not None and r["mean_offpeak"] else None
        out.append({"zone_id": cities.zone_id(city, c["cx"], c["cy"]), "cx": c["cx"], "cy": c["cy"],
                    "n_units": int(c["n_stops"]), "centroid": [float(c["lat"]), float(c["lon"])],
                    "value": None if ratio is None else float(ratio), "n": int(r["n_peak"] + r["n_offpeak"]) if r else 0})
    return sorted(out, key=lambda z: (z["cx"], z["cy"]))
