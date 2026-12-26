"""
Live delay prediction: the feature row of the delay prediction, built for NOW instead of for a past day, and the
model in use (the champion of the nightly job) applied to it.

The features are the same as in training (prediction/build_dataset.py, same SQL for trip progress, mode, calendar,
stop position, weather, traffic and bikes), with t_pred = now:
  exp_delay     the newest Entur estimate of the stop
  last_delay    delay at the last stop the vehicle has passed, its trend, stops ahead, time since that stop
  horizon_s     aimed arrival at the stop - now

For each journey and each requested horizon h (default 5, 15 and 30 min) the stop whose aimed arrival is closest to
now + h is chosen, if it is within HORIZON_TOLERANCE of it. The model predicts the correction to Entur's estimate, so
predicted_delay_s = exp_delay + correction.
"""
import json
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from api import files
from prediction import build_dataset as bd

HORIZONS_S = (300, 900, 1800)
LOOKBACK_H = 3              # as in training: the progress of a journey is read from the last 3 hours
WEATHER_LOOKBACK_S = bd.WEATHER_MAX_AGE_S + 600
CATEGORICAL = ["mode", "operator_ref", "line_ref", "datasource"]  # = prediction.train.CATEGORICAL
CHAMPION_KEY = "prediction/champion.json"
MODEL_REFRESH_S = 600


def horizon_tolerance(h: int) -> int:
    """A stop counts for horizon h if its aimed arrival is within this many seconds of now + h."""
    return max(120, h // 4)


def _lst(paths: list[str]) -> str:
    return "[" + ",".join("'" + p + "'" for p in paths) + "]"


def load(con, now: datetime, datasource: str, line_ref: str | None = None, trip_id: str | None = None) -> bool:
    """Temp tables c, jr, wx, bike_bin, tt as build_dataset._load, for one operator (and line / journey) up to now."""
    win_a, cut = now - timedelta(hours=LOOKBACK_H), int(now.timestamp())
    calls = files.siri_national_files("calls", win_a, now)
    journeys = files.siri_national_files("journeys", win_a, now)
    if not calls or not journeys:
        return False
    where, params = ["datasource = ?", "trip_id IS NOT NULL", "fetched_at <= ?"], [datasource, cut]
    if line_ref:
        where.append("line_ref = ?")
        params.append(line_ref)
    if trip_id:
        where.append("trip_id = ?")
        params.append(trip_id)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE jr AS
        SELECT datasource, trip_id, coalesce(data_frame_ref, '') AS dfr, arg_max(line_ref, fetched_at) AS line_ref,
               arg_max(vehicle_mode, fetched_at) AS mode, arg_max(operator_ref, fetched_at) AS operator_ref,
               arg_max(direction_ref, fetched_at) AS direction_ref
        FROM read_parquet({_lst(journeys)}, union_by_name=true)
        WHERE {' AND '.join(where)}
        GROUP BY datasource, trip_id, dfr""", params)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE c AS
        SELECT datasource, trip_id, coalesce(data_frame_ref, '') AS dfr, call_type, "order" AS ord, stop_point_ref AS stop,
               fetched_at,
               CASE WHEN aimed_arrival IS NOT NULL THEN aimed_arrival ELSE aimed_departure END AS aimed,
               CASE WHEN aimed_arrival IS NOT NULL THEN expected_arrival ELSE expected_departure END AS exp_t,
               CASE WHEN aimed_arrival IS NOT NULL THEN actual_arrival ELSE actual_departure END AS act_t
        FROM read_parquet({_lst(calls)}, union_by_name=true)
        WHERE datasource = ? AND "order" IS NOT NULL AND fetched_at <= ?
          AND trip_id IN (SELECT trip_id FROM jr)""", [datasource, cut])

    wx_files = files.normalized_files("vegvesen", now - timedelta(seconds=WEATHER_LOOKBACK_S), now)
    if wx_files:
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE wx AS
            SELECT location AS site_id, epoch(timestamp) AS ts, max(air_temperature) AS wx_air_temp,
                   max(road_temperature) AS wx_road_temp, max(precipitation_intensity) AS wx_precip,
                   max(wind_speed) AS wx_wind, max(relative_humidity) AS wx_humidity
            FROM read_parquet({_lst(wx_files)}, union_by_name=true)
            WHERE epoch(timestamp) <= {cut}
            GROUP BY location, epoch(timestamp)""")
    else:
        bd._empty_weather(con)
    bike_files = files.normalized_files("oslobysykkel", now - timedelta(minutes=40), now)
    if bike_files:
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE bike_bin AS
            SELECT location AS station_id, (floor(epoch(timestamp) / 300) * 300)::BIGINT AS bin,
                   avg(num_bikes_available) AS bikes, avg(num_docks_available) AS docks
            FROM read_parquet({_lst(bike_files)}, union_by_name=true)
            WHERE epoch(timestamp) <= {cut}
            GROUP BY location, bin""")
    else:
        bd._empty_bikes(con)
    tt_files = files.normalized_files("vegvesen_travel_times", win_a, now)
    if tt_files:
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE tt AS
            SELECT location_id, epoch(period_end) AS ts, max(travel_time_sec) AS travel_time_sec,
                   arg_max(travel_time_trend, period_end) FILTER (WHERE travel_time_trend IS NOT NULL) AS trend,
                   max(free_flow_travel_time_sec) AS free_flow_sec
            FROM read_parquet({_lst(tt_files)}, union_by_name=true)
            WHERE epoch(period_end) <= {cut}
            GROUP BY location_id, epoch(period_end)""")
    else:
        bd._empty_tt(con)
    return True


def make_live_features(con, now: float, horizons=HORIZONS_S) -> int:
    """From the temp tables c and jr (state up to now): one row per journey and horizon -> table `features`."""
    # the newest Entur estimate of every stop that has not been passed yet
    con.execute("""
        CREATE OR REPLACE TEMP TABLE est_now AS
        SELECT datasource, trip_id, dfr, ord, arg_max(stop, fetched_at) AS stop, arg_max(aimed, fetched_at) AS aimed,
               arg_max(exp_t - aimed, fetched_at) AS exp_delay
        FROM c WHERE call_type = 'estimated' AND exp_t IS NOT NULL AND aimed IS NOT NULL
        GROUP BY datasource, trip_id, dfr, ord""")
    bd.trip_progress(con)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE prog_now AS
        SELECT datasource, trip_id, dfr, arg_max(last_ord, avail) AS last_ord, arg_max(last_delay, avail) AS last_delay,
               arg_max(last_act, avail) AS last_act, arg_max(prev_delay, avail) AS prev_delay
        FROM rec2 GROUP BY datasource, trip_id, dfr""")
    con.execute(f"CREATE OR REPLACE TEMP TABLE routes AS SELECT route_id, try_cast(route_type AS INT) AS rt FROM read_parquet('{bd.REFERENCE}/routes.parquet')")
    h_values = ",".join(f"({int(h)}, {horizon_tolerance(int(h))})" for h in horizons)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pick AS
        SELECT e.*, h.h AS horizon_label_s
        FROM est_now e
        LEFT JOIN prog_now p ON p.datasource = e.datasource AND p.trip_id = e.trip_id AND p.dfr = e.dfr
        CROSS JOIN (VALUES {h_values}) h(h, tol)
        WHERE e.aimed > {now} AND (p.last_ord IS NULL OR e.ord > p.last_ord)
          AND abs(e.aimed - ({now} + h.h)) <= h.tol
        QUALIFY row_number() OVER (PARTITION BY e.datasource, e.trip_id, e.dfr, h.h ORDER BY abs(e.aimed - ({now} + h.h)), e.ord) = 1""")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE base AS
        SELECT s.datasource, s.trip_id, s.dfr AS data_frame_ref, s.ord, s.stop, s.aimed, {now}::DOUBLE AS t_pred,
               s.aimed - {now} AS horizon_s, s.horizon_label_s, NULL::DOUBLE AS target, s.exp_delay, p.last_delay,
               p.last_delay - p.prev_delay AS delay_trend,
               s.ord - p.last_ord AS stops_ahead,
               {now} - p.last_act AS since_last_s,
               j.line_ref, coalesce(j.mode, {bd.MODE_FROM_ROUTE_TYPE}) AS mode, j.operator_ref, j.direction_ref,
               {bd.calendar_columns('s.aimed')}
        FROM pick s
        LEFT JOIN prog_now p ON p.datasource = s.datasource AND p.trip_id = s.trip_id AND p.dfr = s.dfr
        LEFT JOIN jr j ON s.datasource = j.datasource AND s.trip_id = j.trip_id AND s.dfr = j.dfr
        LEFT JOIN routes rt ON rt.route_id = j.line_ref""")
    return bd.add_context(con)


class Champion:
    """The model in use, read from S3 (prediction/champion.json) and refreshed every MODEL_REFRESH_S."""

    def __init__(self, s3_client, bucket: str):
        self._s3, self._bucket = s3_client, bucket
        self._lock = threading.Lock()
        self._meta, self._booster, self._checked = None, None, 0.0

    def get(self):
        import lightgbm as lgb
        with self._lock:
            if self._booster is None or time.monotonic() - self._checked > MODEL_REFRESH_S:
                meta = json.loads(self._s3.get_object(Bucket=self._bucket, Key=CHAMPION_KEY)["Body"].read())
                if self._meta is None or meta.get("model_key") != self._meta.get("model_key"):
                    body = self._s3.get_object(Bucket=self._bucket, Key=meta["model_key"])["Body"].read().decode()
                    self._booster = lgb.Booster(model_str=body)
                self._meta, self._checked = meta, time.monotonic()
            return self._meta, self._booster


def predict(booster, df):
    """Entur estimate + the model's correction (as prediction.nightly.predict_champion)."""
    df = df.copy()
    df["bk_bikes_delta"] = df["bk_bikes"] - df["bk_bikes_prev"]
    x = df[booster.feature_name()].copy()
    for c in CATEGORICAL:
        if c in x:  # the model file carries the categories it was trained with
            x[c] = x[c].astype("category")
    return df["exp_delay"].values.astype(float) + booster.predict(x)


def run(con, champion: Champion, datasource: str, line_ref: str | None = None, trip_id: str | None = None,
        horizons=HORIZONS_S, now: datetime | None = None, limit: int = 2000) -> dict:
    """Predictions for the journeys of one operator (optionally one line or journey) as of now."""
    now = now or datetime.now(timezone.utc)
    meta, booster = champion.get()
    out = {"generated_at": now.isoformat(), "model": {k: meta.get(k) for k in ("model_key", "trained_at", "config", "train_days", "holdout_mae", "entur_mae")},
           "horizons_s": list(horizons), "predictions": []}
    if not load(con, now, datasource.upper(), line_ref, trip_id):
        return out
    if not make_live_features(con, now.timestamp(), horizons):
        return out
    df = con.execute("SELECT * FROM features ORDER BY trip_id, horizon_label_s").df()
    df["predicted_delay_s"] = predict(booster, df)
    names = con.execute(f"SELECT stop_id, name FROM read_parquet('{bd.REFERENCE}/stops.parquet')").df()
    df = df.merge(names.rename(columns={"stop_id": "stop", "name": "stop_name"}), on="stop", how="left")
    for r in df.head(limit).itertuples(index=False):
        out["predictions"].append({
            "datasource": _v(r.datasource), "trip_id": _v(r.trip_id), "data_frame_ref": _v(r.data_frame_ref),
            "line_ref": _v(r.line_ref), "mode": _v(r.mode), "stop_point_ref": _v(r.stop), "stop_name": _v(r.stop_name),
            "order": int(r.ord), "horizon_s": int(r.horizon_label_s), "seconds_to_aimed_arrival": _round(r.horizon_s),
            "aimed_arrival": datetime.fromtimestamp(float(r.aimed), timezone.utc).isoformat(),
            "entur_expected_delay_s": _round(r.exp_delay), "predicted_delay_s": _round(r.predicted_delay_s),
            "last_recorded_delay_s": _round(r.last_delay)})
    out["count"] = len(out["predictions"])
    return out


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def _v(v):
    """A value for JSON: a missing one (None, NaN, pandas NA) is null, as one NaN would fail the whole response."""
    return None if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) else v


def _round(v):
    v = _v(v)
    return None if v is None else round(float(v))
