"""
Is there anything that predicts Avinor flight delays at Oslo Gardermoen (OSL)? Weather at the airport and the delay of city transport.

Two periods, because the winter is where weather should matter and the new pipeline is where the data is clean:

  winter   the static study's four windows (20 Dec - 4 Jan, 31 Jan - 7 Feb, 7 - 14 Mar). Weather is read from the RAW
           weather files of those days and normalised in memory (the shared normalised files lost air temperature,
           precipitation and wind; nothing is written to S3). Flights: normalised Avinor departures with delay in
           minutes. City delay: the mean delay of the old Entur zone feed per 30 minutes, clipped to 0 .. 30 min.
  new      14 Nov - 3 Dec 2026: weather from the stops within 3 km of the airport (wx_* of the feature tables), flights as in
           mode_links_extra, city delay from the SIRI feature tables (horizon 300 s, Oslo box).

Per 30 minutes of scheduled departure time: mean flight delay (clipped to -15 .. 120 min) and share of departures more than 15
minutes late. Every series has its period mean removed (centring only, the main design); intervals by bootstrapping whole days.
Check for the new period, label new_rhythm: every series minus its mean of the same day type and half hour on the other days.
  correlations    air temperature, precipitation, wind, city delay at lags of -1 h .. +2 h against the flight measures
  conditions      precipitation (>= 0.1 mm/h), freezing air (<= 0.5 C), snow-like (both), wind >= 8 m/s, against all other half hours

  (set -a; source .env; set +a; unset AWS_PROFILE; PYTHONPATH=. .venv/bin/python -m prediction.avinor_weather_links --out prediction/results/avinor)
"""
import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import polars as pl

from analysis import normalize_data as nd
from analysis.analyze_weather_impact import PERIODS_WA1_WA2_WB_WC
from prediction.mode_links_extra import OSL, km, osl_flights
from prediction.multimodal_links import BBOX, corr_ci, demean, local_time, rhythm_removed, rhythm_slot
from prediction.winter_links import effect_ci

BUCKET = "phdprojectdata"
BIN = 1800
DATA = Path("prediction/data")
FILES_PER_DAY = 48
OSL_WEATHER_KM = 25
WEATHER_COLS = ["air_temperature", "precipitation_intensity", "wind_speed", "road_temperature"]


LATE_MIN = 15  # a departure counts as late above this many minutes (--late-min)


def epoch_s(ts: pd.Series) -> pd.Series:
    """Seconds since 1970 whatever the resolution pandas parsed the timestamps with."""
    return ((pd.to_datetime(ts, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")


def window_days(p) -> list[str]:
    out, d = [], p["start_date"].date()
    while d <= p["end_date"].date():
        out.append(d.isoformat())
        d = d.fromordinal(d.toordinal() + 1)
    return out


def winter_weather(sites: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """30-minute mean of the weather at the given sites, from the raw weather files of the winter windows."""
    if cache.exists():
        return pd.read_parquet(cache)
    s3 = boto3.client("s3")
    keys = []
    for p in PERIODS_WA1_WA2_WB_WC:
        for day in window_days(p):
            ks = sorted(o["Key"] for pg in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"data/parquet/vegvesen/{day}/weather_data")
                        for o in pg.get("Contents", []))
            keys += ks[:: max(1, len(ks) // FILES_PER_DAY)]
    print(f"{len(keys)} raw weather files", flush=True)
    wanted = set(sites["site_id"].astype(str))

    def one(k):
        raw = pl.read_parquet(io.BytesIO(boto3.client("s3").get_object(Bucket=BUCKET, Key=k)["Body"].read()))
        n = nd.normalize_vegvesen(raw)
        if n.is_empty():
            return None
        return n.filter(pl.col("location").is_in(wanted)).select(["location", "timestamp"] + WEATHER_COLS).to_pandas()
    with ThreadPoolExecutor(12) as ex:
        parts = [p for p in ex.map(one, keys) if p is not None and len(p)]
    w = pd.concat(parts, ignore_index=True)
    w["b"] = epoch_s(w["timestamp"]) // BIN
    w = w.groupby(["location", "b"])[WEATHER_COLS].mean().reset_index()
    w.to_parquet(cache)
    return w


def sentinel_free(w: pd.DataFrame) -> pd.DataFrame:
    w = w.copy()
    w["air_temperature"] = w["air_temperature"].where(w["air_temperature"] > -39)
    w["wind_speed"] = w["wind_speed"].where(w["wind_speed"] < 40)
    w["precipitation_intensity"] = w["precipitation_intensity"].where(w["precipitation_intensity"] <= 50)
    return w


def flights_series(fl: pd.DataFrame) -> pd.DataFrame:
    fl = fl[fl["kind"] == "D"].copy() if "kind" in fl else fl.copy()
    fl["b"] = (fl["sched"] // BIN).astype("int64")
    fl["d"] = fl["delay_min"].clip(-15, 120)
    g = fl.groupby("b").agg(flight_delay=("d", "mean"), late_share=("delay_min", lambda x: (x > LATE_MIN).mean()), flights=("d", "size")).reset_index()
    return g[g["flights"] >= 3]


def analyse(panel: pd.DataFrame, label: str, out: Path, rhythm: bool = False) -> None:
    """rhythm=True (check, not the main design): every series minus its mean of the same day type and half hour on the other
    days instead of the period mean; the conditions are still defined by the raw weather."""
    panel = panel.sort_values("b").reset_index(drop=True)
    panel = panel.join(local_time(panel["b"] * BIN))
    cols = [c for c in ["air_temperature", "precipitation_intensity", "wind_speed", "city_delay", "flight_delay", "late_share"] if c in panel]
    d = rhythm_removed(panel, cols, rhythm_slot(panel, half_hour=True)) if rhythm else demean(panel, cols, ["period"])
    print(f"\n=== {label}: {len(d)} half hours, {d['day'].nunique()} days, flights per half hour {panel['flights'].mean():.1f}", flush=True)
    idx = d.set_index("b")
    rows = []
    for x in [c for c in ["air_temperature", "precipitation_intensity", "wind_speed", "city_delay"] if c in d]:
        for y in ["flight_delay", "late_share"]:
            for lag in range(-2, 5):  # lag > 0: the flights are read `lag` half hours after x
                ys = idx[y].reindex(d["b"].values + lag).values
                rows.append({"period": label, "x": x, "y": y, "x_leads_by_min": lag * 30, **corr_ci(d[x].values.astype(float), ys, d["day"].values)})
    cor = pd.DataFrame(rows)
    print("correlation of the residuals (lag 0 and the strongest lag of each pair)")
    best = cor.assign(a=cor["r"].abs()).sort_values("a", ascending=False).drop_duplicates(["x", "y"])
    print(pd.concat([cor[cor["x_leads_by_min"] == 0], best]).drop_duplicates(["x", "y", "x_leads_by_min"]).sort_values(["y", "x"])
          .drop(columns="a", errors="ignore").round(3).to_string(index=False), flush=True)
    cor.to_csv(out / f"correlations_{label}.csv", index=False)
    wx = panel["precipitation_intensity"], panel["air_temperature"], panel["wind_speed"]
    precip, air, wind = (c.values for c in wx)
    conds = {"precipitation >= 0.1 mm/h": precip >= 0.1, "freezing air (<= 0.5 C)": air <= 0.5,
             "snow-like (precip >= 0.1 and air <= 0.5)": (precip >= 0.1) & (air <= 0.5), "wind >= 8 m/s": wind >= 8}
    eff = []
    for name, m in conds.items():
        m = np.nan_to_num(m.astype(float)).astype(bool)
        ref = ~m & ~np.isnan(precip)
        for y in ["flight_delay", "late_share"] + (["city_delay"] if "city_delay" in d else []):
            e = effect_ci(d.assign(day=d["day"]), m, ref, y)
            if e:
                eff.append({"period": label, "condition": name, "outcome": y, "effect": e[0], "lo": e[1], "hi": e[2], "lo90": e[4], "hi90": e[5], "half_hours": e[3],
                            "reference_mean": float(panel.loc[ref, y].mean())})
    eff = pd.DataFrame(eff)
    eff.to_csv(out / f"conditions_{label}.csv", index=False)
    print("\nEFFECT OF A CONDITION (residual difference to all other half hours)")
    print(eff.round(3).to_string(index=False), flush=True)


def build_winter() -> pd.DataFrame:
    sites = pd.read_parquet("prediction/reference/weather_sites.parquet").dropna(subset=["lat", "lon"])
    near = sites[km(sites["lat"], sites["lon"], OSL[0], OSL[1]) <= OSL_WEATHER_KM]
    print(f"weather sites within {OSL_WEATHER_KM} km of OSL: {len(near)}", flush=True)
    w = sentinel_free(winter_weather(near, DATA / "winter_weather_osl_raw.parquet"))
    w = w.groupby("b")[WEATHER_COLS].mean().reset_index()
    fls = []
    for i, p in enumerate(PERIODS_WA1_WA2_WB_WC):
        days = window_days(p)
        fls.append(flights_series(osl_flights([days[0], days[-1]], DATA / f"osl_flights_w{i}.parquet")).assign(period="winter"))
    fl = pd.concat(fls)
    g = fl.merge(w, on="b", how="left")
    city = pd.read_parquet(DATA / "winter_combined.parquet")
    city["b"] = epoch_s(city["minute"]) // BIN
    city["mean_delay_sec"] = city["mean_delay_sec"].clip(0, 1800)
    c = city.groupby("b")["mean_delay_sec"].mean().rename("city_delay").reset_index()
    return g.merge(c, on="b", how="left")


def build_new(data: str) -> pd.DataFrame:
    import duckdb
    w = duckdb.sql(f"""
        SELECT (aimed // {BIN})::BIGINT AS b, avg(CASE WHEN wx_age_s <= 7200 AND wx_air_temp > -30 THEN wx_air_temp END) AS air_temperature,
               avg(CASE WHEN wx_age_s <= 7200 AND wx_precip <= 50 THEN wx_precip END) AS precipitation_intensity,
               avg(CASE WHEN wx_age_s <= 7200 AND wx_wind < 40 THEN wx_wind END) AS wind_speed
        FROM read_parquet('{data}/features_*.parquet') WHERE horizon_s = 300
          AND sqrt(pow((stop_lon - {OSL[1]}) * 111.32 * cos(radians(60)), 2) + pow((stop_lat - {OSL[0]}) * 111.32, 2)) <= 3 GROUP BY 1""").df()
    c = duckdb.sql(f"""SELECT (aimed // {BIN})::BIGINT AS b, avg(target) AS city_delay, count(*) AS n FROM read_parquet('{data}/features_*.parquet')
                       WHERE horizon_s = 300 AND {BBOX} AND mode IN ('bus','tram','metro') AND abs(target) < 3600 GROUP BY 1 HAVING count(*) >= 20""").df()
    fl = flights_series(pd.read_parquet(DATA / "osl_flights.parquet")).assign(period="new")
    return fl.merge(w, on="b", how="left").merge(c[["b", "city_delay"]], on="b", how="left")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/avinor")
    ap.add_argument("--skip", choices=["winter", "new"], default=None)
    ap.add_argument("--late-min", type=float, default=15, help="a departure is late above this many minutes (default 15; flight_delay is the mean delay, unaffected)")
    args = ap.parse_args()
    global LATE_MIN
    LATE_MIN = args.late_min
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.skip != "new":
        p = build_new(args.data)
        analyse(p, "new", out)
        analyse(p, "new_rhythm", out, rhythm=True)
    if args.skip != "winter":
        analyse(build_winter(), "winter", out)


if __name__ == "__main__":
    main()
