"""
API v1 without AWS: keys and roles, the statistics (Moran's I against esda, Pearson, peak ratio, lagged correlation),
collector management against a fake AWS, analysis jobs, and the live prediction features (nothing from after now).
"""
import os
import pathlib
import sys
import tempfile
import warnings
from datetime import datetime, timedelta, timezone

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
os.environ["S3_BUCKET_NAME"] = ""  # jobs in memory
import numpy as np

from api import config

config.BUCKET = ""
config.API_KEY = "r" * 20
from fastapi.testclient import TestClient

from api import aws, indicators, jobs, registry, spatial, stats
from api.main import app
from api.routers import analysis as analysis_router

READ = ADMIN = {"X-API-Key": "r" * 20}  # one key for everything
c = TestClient(app)

# ---- keys and roles ----
assert c.get("/api/v1/health").status_code == 200 and c.get("/health").status_code == 200  # no key
assert c.get("/api/v1/sources").status_code == 401
assert c.get("/api/v1/sources", headers={"X-API-Key": "wrong" * 4}).status_code == 401
assert c.get("/api/v1/sources", headers=READ).status_code == 200
NORM = {"mode": "incremental"}
assert c.post("/api/v1/normalization/runs", json=NORM).status_code == 401
paths = c.get("/openapi.json").json()["paths"]
for p in ["/api/v1/sources", "/api/v1/collectors", "/api/v1/normalization/runs", "/api/v1/health", "/api/v1/sources/{source_id}/health",
          "/api/v1/indicators/{indicator}", "/api/v1/zones/{indicator}", "/api/v1/analysis/peak-ratio", "/api/v1/analysis/correlation",
          "/api/v1/analysis/spatial", "/api/v1/predictions/{indicator}", "/api/v1/jobs/{job_id}"]:
    assert p in paths, p
# the collectors run only on their schedules: nothing in the API starts, stops or changes them
assert not [p for p in paths if p.startswith("/api/v1/collectors/")] and list(paths["/api/v1/collectors"]) == ["get"]
assert c.post("/api/v1/collectors/avinor/stop", headers=ADMIN).status_code in (404, 405)
assert "/siri/delays" not in paths  # the 0.2 paths answer but are not documented
print("keys and routes ok")

# ---- the browser client: served without a key, and callable from another origin ----
r = c.get("/app")
assert r.status_code == 200 and r.headers["content-type"].startswith("text/html") and "/api/v1" in r.text
assert "/app" not in paths
r = c.options("/api/v1/indicators", headers={"Origin": "null", "Access-Control-Request-Method": "GET",
                                             "Access-Control-Request-Headers": "x-api-key"})
assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*", r.headers
assert c.get("/api/v1/sources", headers={**READ, "Origin": "http://localhost:8000"}).headers["access-control-allow-origin"] == "*"
print("dashboard and CORS ok")

# ---- days with data, from the date folders of the collectors ----
listed_folders = {"entur_siri_national": ["2026-11-15", "2026-11-16"], "vegvesen": ["2026-11-16"], "avinor": ["2026-11-14"],
                  "oslobysykkel": []}
calls = []
aws.day_folders = lambda folder: calls.append(folder) or listed_folders[folder]
indicators._availability["value"] = None
av = c.get("/api/v1/availability", headers=READ).json()
assert av["first_day"] == "2026-11-14" and av["last_day"] == "2026-11-16", av
assert [d["date"] for d in av["days"]] == ["2026-11-14", "2026-11-15", "2026-11-16"]
by_day = {d["date"]: d for d in av["days"]}
assert by_day["2026-11-15"]["indicators"] == ["transit_activity", "transit_delay"]
assert set(by_day["2026-11-16"]["indicators"]) == {"transit_activity", "transit_delay", "air_temperature", "road_temperature",
                                                   "precipitation", "travel_time_ratio"}
assert by_day["2026-11-14"]["indicators"] == ["flight_delay"] and av["indicator_folder"]["bikes_available"] == "oslobysykkel"
assert sorted(calls) == sorted(listed_folders)  # one listing per folder (vegvesen serves two sources) ...
c.get("/api/v1/availability", headers=READ)
assert len(calls) == len(listed_folders)  # ... and cached
assert c.get("/api/v1/availability").status_code == 401
print("availability ok")

# ---- Moran's I equals esda (same weights) ----
rng = np.random.default_rng(1)
cells = [(i, j) for i in range(8) for j in range(8) if rng.random() > 0.15] + [(20, 20)]  # one isolated cell
cent = [(59.9 + 0.009 * i, 10.7 + 0.018 * j) for i, j in cells]
y = np.array([i + j + rng.normal(0, 2) for i, j in cells])
nb = spatial.queen_neighbours(cells, cent)
assert all(nb[i] for i in range(len(cells))), "every zone has neighbours (fallback for the isolated one)"
assert all(i in nb[j] for i in range(len(nb)) for j in nb[i]), "symmetric"
m = spatial.moran(y, nb, permutations=499)
from esda.moran import Moran, Moran_Local
from libpysal.weights import W

w = W({i: n for i, n in enumerate(nb)})
w.transform = "r"
yo = np.array([y[i] for i in w.id_order])
ref = Moran(yo, w, permutations=499)
assert abs(m["I"] - ref.I) < 1e-9 and abs(m["EI"] - ref.EI) < 1e-12, (m["I"], ref.I)
assert m["I"] > 0.3 and m["p_sim"] < 0.01
loc = Moran_Local(yo, w, permutations=499, seed=1)
mine = {i: l["local_I"] for i, l in enumerate(m["local"])}
assert max(abs(mine[i] - v) for i, v in zip(w.id_order, loc.Is)) < 1e-9, "local I equals esda"
assert sum(l["cluster"] in ("HH", "LL") for l in m["local"]) > 5
checker = np.array([(i + j) % 2 for i, j in cells], dtype=float)
assert spatial.moran(checker, nb, permutations=199)["I"] < 0  # a checkerboard is negatively autocorrelated
print(f"Moran ok: I = {m['I']:.3f} (esda {ref.I:.3f})")

# ---- Pearson, peak ratio ----
x = rng.normal(size=200)
yy = 0.6 * x + rng.normal(size=200)
r = stats.pearson(x, yy)
assert abs(r["r"] - np.corrcoef(x, yy)[0, 1]) < 1e-12 and r["ci95"][0] < r["r"] < r["ci95"][1] and r["p"] < 1e-6
assert stats.pearson([1, 2, float("nan"), 4, 5], [2, 4, 6, 8, 10])["n"] == 4
# Monday 2026-12-07: local 08:00 is peak, local 12:00 is not; Saturday 08:00 is not
pts = [(datetime(2026, 12, 7, 7, tzinfo=timezone.utc), 10.0), (datetime(2026, 12, 7, 11, tzinfo=timezone.utc), 5.0),
       (datetime(2026, 12, 12, 7, tzinfo=timezone.utc), 5.0)]
pr = stats.peak_ratio(pts)
assert pr["ratio"] == 2.0 and pr["n_peak"] == 1 and pr["n_offpeak"] == 2
print("Pearson and peak ratio ok")

# ---- lagged correlation on a full grid of buckets (a gap must not shift the lag) ----
start = datetime(2026, 12, 7, tzinfo=timezone.utc)
grid = [start + timedelta(minutes=15 * k) for k in range(96)]
a_vals = {t.isoformat(): float(np.sin(k / 5)) for k, t in enumerate(grid)}
b_vals = {t.isoformat(): float(np.sin((k - 2) / 5)) for k, t in enumerate(grid) if k != 40}  # b follows a by 2 buckets, one gap
fake = {"a": a_vals, "b": b_vals}
indicators_series = indicators.series
indicators.series = lambda ind_, city, s, e, b, max_siri_hours=0: [{"ts": k, "value": v} for k, v in fake[ind_].items()]
res = analysis_router.run_correlation({"series": [{"indicator": "a", "city": "oslo"}, {"indicator": "b", "city": "oslo"}],
                                       "start": start.isoformat(), "end": (start + timedelta(days=1)).isoformat(),
                                       "bucket": "15min", "lag_buckets": 2})
assert res["pairs"][0]["r"] > 0.999, res["pairs"][0]
indicators.series = indicators_series
print("lagged correlation ok")

# ---- jobs (in memory, run in a thread when not on Lambda) ----
jobs.RUNNERS["test.ok"] = lambda req: {"double": req["x"] * 2}
jobs.RUNNERS["test.fail"] = lambda req: 1 / 0
j = jobs.create("test.ok", {"x": 21})
assert jobs.execute(j["id"])["result"] == {"double": 42}
assert jobs.execute(j["id"])["status"] == "done"  # a second delivery does not run it again
f = jobs.execute(jobs.create("test.fail", {})["id"])
assert f["status"] == "failed" and "ZeroDivisionError" in f["error"]
assert c.get(f"/api/v1/jobs/{j['id']}", headers=READ).json()["result"] == {"double": 42}
assert c.get("/api/v1/jobs/" + "0" * 32, headers=READ).status_code == 404
assert c.post("/api/v1/analysis/spatial", headers=READ, json={"indicator": "transit_delay", "cities": ["atlantis"],
                                                               "start": "2026-12-01T00:00", "end": "2026-12-02T00:00"}).status_code == 422
assert c.post("/api/v1/analysis/peak-ratio", headers=READ, json={"indicator": "transit_activity", "city": "oslo",
                                                                  "start": "2026-12-01T00:00", "end": "2026-12-10T00:00"}).status_code == 422  # > 7 days
print("jobs ok")

# ---- collector state (read only) against a fake AWS ----
aws.physical_id = lambda stack, logical: f"{stack}-{logical}-X"
aws.get_schedule = lambda name: {"Name": name, "State": "ENABLED", "ScheduleExpression": "rate(1 minute)"}
aws.function_configuration = lambda name: {"FunctionName": name, "MemorySize": 512, "Timeout": 75, "LastModified": "x"}
aws.newest_file = lambda source, now: now - timedelta(seconds=10)
r = c.get("/api/v1/collectors", headers=READ).json()
assert {v["id"] for v in r} == set(registry.COLLECTORS) and all(v["schedule"]["state"] == "ENABLED" for v in r)
assert all(s["status"] == "OK" for v in r for s in v["sources"]) and all(v["trigger"] == "automatic (schedule)" for v in r)
# normalization runs: validation, and the normalizer is invoked with the job id
invoked = []
aws.invoke_async = lambda fn, payload: invoked.append((fn, payload))
assert c.post("/api/v1/normalization/runs", headers=ADMIN, json={"mode": "reprocess", "source": "entur", "start_date": "2026-12-01"}).status_code == 422
assert c.post("/api/v1/normalization/runs", headers=ADMIN, json={"mode": "reprocess", "source": "avinor", "start_date": "2026-12-01",
                                                                  "end_date": "2026-12-20"}).status_code == 422
r = c.post("/api/v1/normalization/runs", headers=ADMIN, json={"mode": "reprocess", "source": "avinor", "start_date": "2026-12-01", "end_date": "2026-12-02"})
assert r.status_code == 202 and r.json()["request"]["days"] == ["2026-12-01", "2026-12-02"]
assert invoked[-1] == ("phd-normalizer-NormalizeFunction-X", {"phd_job": r.json()["id"], "jobs_prefix": config.JOBS_PREFIX})
print("collector state and normalization runs ok")

# ---- live features: the newest state up to now, the stop nearest to now + horizon, nothing from after now ----
import duckdb
import pandas as pd

from prediction import build_dataset as bd
from prediction import live

ref = pathlib.Path(tempfile.mkdtemp())
pd.DataFrame({"stop_id": [f"S{i}" for i in range(1, 9)], "name": list("abcdefgh"), "lat": [59.9] * 8,
              "lon": [10.75 + 0.001 * i for i in range(8)]}).to_parquet(ref / "stops.parquet")
pd.DataFrame({"site_id": ["W1"], "name": ["w"], "lat": [59.9], "lon": [10.75]}).to_parquet(ref / "weather_sites.parquet")
pd.DataFrame({"station_id": ["B1"], "name": ["b"], "lat": [59.9], "lon": [10.75], "capacity": [20]}).to_parquet(ref / "bike_stations.parquet")
pd.DataFrame({"location_id": ["R1"], "lat": [59.9005], "lon": [10.75]}).to_parquet(ref / "traffic_vertices.parquet")
pd.DataFrame({"route_id": ["L:1"], "route_type": ["700"]}).to_parquet(ref / "routes.parquet")
bd.REFERENCE = ref
NOW = 1_800_000_000.0
con = duckdb.connect()
rows = []
for o in range(1, 9):  # stops every 5 min, stop 1 at NOW - 10 min
    aimed = NOW - 600 + 300 * (o - 1)
    rows.append(("X", "t1", "d", "estimated", o, f"S{o}", NOW - 900, aimed, aimed + 30, None))   # old estimate
    rows.append(("X", "t1", "d", "estimated", o, f"S{o}", NOW - 60, aimed, aimed + 90, None))    # newest before now
    rows.append(("X", "t1", "d", "estimated", o, f"S{o}", NOW + 60, aimed, aimed + 999, None))   # from the future
for o, fetched, d in ((1, NOW - 500, 40), (2, NOW - 200, 80)):
    aimed = NOW - 600 + 300 * (o - 1)
    rows.append(("X", "t1", "d", "recorded", o, f"S{o}", fetched, aimed, None, aimed + d))
rows.append(("X", "t1", "d", "recorded", 3, "S3", NOW + 30, NOW, None, NOW + 100))  # recorded after now: unknown at now
con.execute("CREATE TABLE c0 (datasource VARCHAR, trip_id VARCHAR, dfr VARCHAR, call_type VARCHAR, ord BIGINT, stop VARCHAR,"
            " fetched_at BIGINT, aimed DOUBLE, exp_t DOUBLE, act_t DOUBLE)")
con.executemany("INSERT INTO c0 VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
con.execute(f"CREATE TEMP TABLE c AS SELECT * FROM c0 WHERE fetched_at <= {NOW}")  # what live.load keeps
con.execute("CREATE TEMP TABLE jr AS SELECT 'X' datasource, 't1' trip_id, 'd' dfr, 'L:1' line_ref, NULL::VARCHAR mode, 'OP' operator_ref, '0' direction_ref")
bd._empty_weather(con); bd._empty_bikes(con); bd._empty_tt(con)
n = live.make_live_features(con, NOW, horizons=(300, 900))
f = con.execute("SELECT * FROM features ORDER BY horizon_label_s").df()
assert n == 2, f
h5, h15 = f.iloc[0], f.iloc[1]
# aimed: stop 3 = NOW, stop 4 = NOW + 300, stop 6 = NOW + 900
assert h5.ord == 4 and h5.horizon_s == 300 and h15.ord == 6 and h15.horizon_s == 900
assert h5.exp_delay == 90 and h15.exp_delay == 90  # newest estimate fetched before now, not the future one
assert h5.last_delay == 80 and h5.delay_trend == 40 and h5.stops_ahead == 2  # stop 3's record came after now
assert abs(h5.since_last_s - (NOW - (NOW - 300 + 80))) < 1e-6 and h5["mode"] == "bus" and pd.isna(h5.target)
print("live features ok")
print("API v1 tests passed")
