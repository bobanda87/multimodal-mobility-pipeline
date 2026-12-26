"""
Which links between the modes exist at all, before any model? (the question a prediction model cannot answer)

Weather, bike rentals, road congestion and delays share the daily rhythm and the weather of the day, so their plain
correlation is a description of how they move together, causes shared on a bad day included, not proof of influence
(the static study's week windows flip sign between weeks for that reason: bike rentals and temperature differ between days).
The correlations are therefore taken as they are (main), and the level of the whole day removed only as a check; the
daily rhythm removed (mean of the same day type and hour on the other days) is a second check, in city_links_rhythm.csv.
Two designs:

  city level     one value per 15 minutes for Oslo: precipitation, temperature, wind, road congestion (tt_ratio of
                 the travel time sites), bike rentals (drops of bikes available, summed over all stations), delay of
                 buses and trams, delay of metro, number of realised stop events (a proxy for vehicles in service).
                 Tests physical mechanisms: weather -> bike rentals, weather -> congestion, congestion -> delay,
                 bike rentals <-> delay at lags from -1 h to +1 h. Interval: bootstrap over whole days.
  station level  bike station x 15 minutes: rentals at the station against the delay of the public transport stops
                 within 300 m. With the city-wide value of each 15 minutes also removed, only the local difference
                 is left: does a station with unusually many rentals have unusually late vehicles nearby, and does it
                 follow a delay (substitution: late vehicles push people to bikes)?

  PYTHONPATH=. .venv/bin/python -m prediction.multimodal_links --data prediction/data --out prediction/results/links_2026-12-03
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from api import files
from prediction.s3db import connect

BBOX = "stop_lat BETWEEN 59.80 AND 60.05 AND stop_lon BETWEEN 10.55 AND 10.95"
STATION_RADIUS_KM = 0.3
BIN_S = 900
STATION_FILE = Path("prediction/reference/bike_stations.parquet")


def load_pt(data_dir: str) -> pd.DataFrame:
    """One row per (trip, stop) event in Oslo: horizon 300 s rows only, so no event is counted three times."""
    return duckdb.sql(f"""
        SELECT stop, stop_lat, stop_lon, aimed, target, mode, wx_precip, wx_air_temp, wx_wind, wx_age_s, wx_dist_km,
               tt_ratio, tt_dist_m
        FROM read_parquet('{data_dir}/features_*.parquet') WHERE horizon_s = 300 AND {BBOX}""").df()


def load_bikes(days: list[str], cache: Path) -> pd.DataFrame:
    """Bike rentals per station and 15 minutes = drops of bikes available between consecutive 5-minute bins."""
    if cache.exists():
        return pd.read_parquet(cache)
    a = datetime.fromisoformat(days[0]).replace(tzinfo=timezone.utc)
    b = datetime.fromisoformat(days[-1]).replace(tzinfo=timezone.utc).replace(hour=23, minute=59)
    listed = ",".join(f"'{f}'" for f in files.normalized_files("oslobysykkel", a, b))
    out = connect().execute(f"""
        WITH b AS (SELECT location AS station, (floor(epoch(timestamp) / 300) * 300)::BIGINT AS bin5,
                          avg(num_bikes_available) AS bikes
                   FROM read_parquet([{listed}], union_by_name=true) GROUP BY 1, 2),
        d AS (SELECT station, bin5, bikes, lag(bikes) OVER w AS prev, lag(bin5) OVER w AS prev_bin
              FROM b WINDOW w AS (PARTITION BY station ORDER BY bin5))
        SELECT station, (floor(bin5 / {BIN_S}) * {BIN_S})::BIGINT AS bin, sum(greatest(prev - bikes, 0)) AS dep,
               sum(greatest(bikes - prev, 0)) AS arr, avg(bikes) AS bikes, count(*) AS n5
        FROM d WHERE prev IS NOT NULL AND bin5 - prev_bin = 300 GROUP BY 1, 2""").df()
    out.to_parquet(cache)
    return out


def local_time(seconds: pd.Series) -> pd.DataFrame:
    t = pd.to_datetime(seconds, unit="s", utc=True).dt.tz_convert("Europe/Oslo")
    return pd.DataFrame({"how": t.dt.dayofweek * 24 + t.dt.hour, "qow": t.dt.dayofweek * 96 + t.dt.hour * 4 + t.dt.minute // 15,
                         "day": t.dt.strftime("%Y-%m-%d")}, index=seconds.index)


def demean(df: pd.DataFrame, cols: list[str], by: list[str]) -> pd.DataFrame:
    return df.assign(**{c: df[c] - df.groupby(by)[c].transform("mean") for c in cols})


def rhythm_slot(t: pd.DataFrame, half_hour: bool = False) -> pd.Series:
    """Day type (weekday / weekend) x hour of the day, or x half hour, from the `how` / `qow` columns of local_time."""
    if half_hour:
        return (t["qow"] // 96 >= 5).astype(int) * 100 + (t["qow"] % 96) // 2
    return (t["how"] // 24 >= 5).astype(int) * 100 + t["how"] % 24


def rhythm_removed(df: pd.DataFrame, cols: list[str], slot: pd.Series, min_n: int = 8) -> pd.DataFrame:
    """Labelled check, not the main design: each column minus its mean in the same slot (day type x time of day) on the
    OTHER days of the period (the own day is left out, as in mode_influence.rhythm_resid). Missing when fewer than min_n
    values of the other days are in the slot."""
    out = df.copy()
    for c in cols:
        v = df[c].astype(float)
        ok, v0 = v.notna().astype(float), v.fillna(0.0)
        n = ok.groupby(slot).transform("sum") - ok.groupby([slot, df["day"]]).transform("sum")
        s = v0.groupby(slot).transform("sum") - v0.groupby([slot, df["day"]]).transform("sum")
        out[c] = v - s / n.where(n >= min_n)
    return out


def corr_ci(x: np.ndarray, y: np.ndarray, day: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    """Pearson r with a 95% interval (lo, hi) and a 90% interval (lo90, hi90, the one a two one-sided equivalence test at 5% uses)
    from resampling whole days (neighbouring quarters of an hour are not independent)."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y, day = x[ok], y[ok], day[ok]
    if len(x) < 50 or x.std() == 0 or y.std() == 0:
        return {"n": int(len(x))}
    g = pd.DataFrame({"d": day, "n": 1.0, "x": x, "y": y, "xx": x * x, "yy": y * y, "xy": x * y}).groupby("d").sum()
    m = g[["n", "x", "y", "xx", "yy", "xy"]].values

    def r(s):
        n, sx, sy, sxx, syy, sxy = s
        den = np.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))
        return (n * sxy - sx * sy) / den if den > 0 else np.nan
    rng = np.random.default_rng(seed)
    boot = [r(m[rng.integers(0, len(m), len(m))].sum(axis=0)) for _ in range(n_boot)]
    return {"n": int(len(x)), "r": float(r(m.sum(axis=0))), "lo": float(np.nanquantile(boot, 0.025)),
            "hi": float(np.nanquantile(boot, 0.975)), "lo90": float(np.nanquantile(boot, 0.05)), "hi90": float(np.nanquantile(boot, 0.95))}


def city_panel(pt: pd.DataFrame, bikes: pd.DataFrame) -> pd.DataFrame:
    pt = pt.assign(bin=(pt["aimed"] // BIN_S).astype("int64"))
    wx_ok = (pt["wx_dist_km"] <= 15) & (pt["wx_age_s"] <= 7200)
    pt["precip"] = pt["wx_precip"].where(wx_ok & (pt["wx_precip"] <= 50))
    pt["temp"] = pt["wx_air_temp"].where(wx_ok & (pt["wx_air_temp"] > -30))
    pt["wind"] = pt["wx_wind"].where(wx_ok & (pt["wx_wind"] < 40))
    road = pt["mode"].isin(["bus", "tram"])
    pt["tt"] = pt["tt_ratio"].where(road & (pt["tt_dist_m"] <= 300))
    pt["delay_road"] = pt["target"].where(road)
    pt["delay_metro"] = pt["target"].where(pt["mode"] == "metro")
    g = pt.groupby("bin").agg(events=("target", "size"), precip=("precip", "mean"), temp=("temp", "mean"),
                              wind=("wind", "mean"), tt=("tt", "mean"), delay_road=("delay_road", "mean"),
                              delay_metro=("delay_metro", "mean"))
    b = bikes.assign(bin=bikes["bin"] // BIN_S).groupby("bin").agg(rentals=("dep", "sum"), returns=("arr", "sum"),
                                                                      stations=("station", "nunique"))
    g = g.join(b, how="inner")
    g = g[(g["events"] >= 200) & (g["stations"] >= 150)].reset_index()
    return g.join(local_time(g["bin"] * BIN_S))


def city_links(g: pd.DataFrame) -> list[dict]:
    cols = ["precip", "temp", "wind", "tt", "rentals", "returns", "delay_road", "delay_metro", "events"]
    d = g.copy()
    out = []

    def add(label, x, y, lag=0):
        # lag > 0: y is read `lag` quarters of an hour after x (looked up by time, the night has gaps)
        shifted = d.set_index("bin")[y].reindex(d["bin"].values + lag).values
        r = corr_ci(d[x].values, shifted, d["day"].values)
        out.append({"pair": label, "x": x, "y": y, "lag_bins": lag, **r})
    for x in ["precip", "temp", "wind"]:
        for y in ["rentals", "tt", "delay_road", "events"]:
            add(f"{x} -> {y}", x, y)
    add("congestion -> road delay", "tt", "delay_road")
    add("congestion -> road delay (+1 h)", "tt", "delay_road", 4)
    add("congestion -> events", "tt", "events")
    for lag in range(-4, 5):
        add(f"rentals -> road delay (lag {lag * 15:+d} min)", "rentals", "delay_road", lag)
    add("rentals -> metro delay", "rentals", "delay_metro")
    add("road delay -> rentals (+30 min)", "delay_road", "rentals", 2)
    # the same two links with weather and congestion taken out of both sides
    ctl = d[["precip", "temp", "wind", "tt"]].fillna(0)
    ctl = np.column_stack([np.ones(len(ctl)), ctl.values])
    resid = lambda v, ok: v - ctl[ok] @ np.linalg.lstsq(ctl[ok], v, rcond=None)[0]
    for x, y, label in [("rentals", "delay_road", "rentals -> road delay | weather, congestion"),
                        ("rentals", "delay_metro", "rentals -> metro delay | weather, congestion")]:
        ok = d[[x, y]].notna().all(axis=1).values
        xr, yr = np.full(len(d), np.nan), np.full(len(d), np.nan)
        xr[ok], yr[ok] = resid(d[x].values[ok], ok), resid(d[y].values[ok], ok)
        out.append({"pair": label, "x": x, "y": y, "lag_bins": 0, **corr_ci(xr, yr, d["day"].values)})
    # the same links when the level of the whole day is removed as well: what is left happens within a day
    dd = demean(d, cols, ["day"])
    for x, y in [("rentals", "delay_road"), ("rentals", "delay_metro"), ("tt", "delay_road"), ("precip", "rentals"),
                 ("precip", "tt"), ("precip", "delay_road"), ("temp", "rentals")]:
        out.append({"pair": f"{x} -> {y} | day level removed", "x": x, "y": y, "lag_bins": 0,
                    **corr_ci(dd[x].values, dd[y].values, dd["day"].values)})
    return out


def station_panel(pt: pd.DataFrame, bikes: pd.DataFrame, modes: list[str] | None) -> pd.DataFrame:
    st = pd.read_parquet(STATION_FILE)[["station_id", "lat", "lon"]]
    st["station_id"] = st["station_id"].astype(str)
    stops = pt[["stop", "stop_lat", "stop_lon"]].drop_duplicates("stop")
    cos = np.cos(np.radians(60))
    dx = (stops["stop_lon"].values[:, None] - st["lon"].values[None, :]) * 111.32 * cos
    dy = (stops["stop_lat"].values[:, None] - st["lat"].values[None, :]) * 111.32
    i, j = np.nonzero(np.hypot(dx, dy) <= STATION_RADIUS_KM)
    near = pd.DataFrame({"stop": stops["stop"].values[i], "station": st["station_id"].values[j]})
    sub = pt if modes is None else pt[pt["mode"].isin(modes)]
    sb = sub.assign(bin=(sub["aimed"] // BIN_S).astype("int64") * BIN_S).groupby(["stop", "bin"]).agg(
        s=("target", "sum"), n=("target", "size")).reset_index()
    m = sb.merge(near, on="stop").groupby(["station", "bin"]).agg(s=("s", "sum"), n=("n", "sum")).reset_index()
    m = m[m["n"] >= 3]
    m["delay"] = m["s"] / m["n"]
    bk = bikes.assign(station=bikes["station"].astype(str))[["station", "bin", "dep", "bikes"]]
    p = m[["station", "bin", "delay", "n"]].merge(bk, on=["station", "bin"])
    z = st.assign(zone=(st["lat"] / 0.01).round().astype(int).astype(str) + "_" + (st["lon"] / 0.02).round().astype(int).astype(str))
    p = p.merge(z[["station_id", "zone"]].rename(columns={"station_id": "station"}), on="station")
    return p.join(local_time(p["bin"]))


def zone_panel(p: pd.DataFrame) -> pd.DataFrame:
    """About 1 km cells: the rentals of a single station in a quarter of an hour are mostly 0 or 1, a cell has enough."""
    p = p.assign(w=p["delay"] * p["n"])
    z = p.groupby(["zone", "bin"]).agg(dep=("dep", "sum"), w=("w", "sum"), n=("n", "sum"), how=("how", "first"), day=("day", "first"),
                                       stations=("station", "nunique")).reset_index()
    z["delay"] = z["w"] / z["n"]
    return z[z["stations"] >= 2].rename(columns={"zone": "station"})


def station_links(p: pd.DataFrame, label: str) -> list[dict]:
    out = []
    p = p.sort_values(["station", "bin"]).reset_index(drop=True)
    within = demean(p, ["dep", "delay"], ["station"])  # the mean of the station removed
    local = demean(within, ["dep", "delay"], ["bin"])  # and the city-wide value of that quarter of an hour
    for design, d in [("within station", within), ("local difference", local)]:
        for lag in range(-4, 5):
            # lag > 0: the delay is read `lag` quarters of an hour BEFORE the rentals (a delay followed by rentals)
            dly = d.assign(bin=d["bin"] + lag * BIN_S)[["station", "bin", "delay"]]
            m = d[["station", "bin", "dep", "day"]].merge(dly, on=["station", "bin"], suffixes=("", "_d"))
            out.append({"subset": label, "design": design, "delay_leads_rentals_by_min": lag * 15,
                        **corr_ci(m["delay"].values, m["dep"].values, m["day"].values)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/links")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    print("days", days[0], "..", days[-1], flush=True)
    pt = load_pt(args.data)
    bikes = load_bikes(days, Path(args.data) / "bike_15min.parquet")
    print(f"Oslo stop events {len(pt)}, bike station-quarters {len(bikes)}", flush=True)
    g = city_panel(pt, bikes)
    city = pd.DataFrame(city_links(g))
    city.to_csv(out / "city_links.csv", index=False)
    print(f"\nCITY LEVEL ({len(g)} quarters of an hour, raw)")
    print(city.round(3).to_string(index=False), flush=True)
    cols = ["precip", "temp", "wind", "tt", "rentals", "returns", "delay_road", "delay_metro", "events"]
    city_r = pd.DataFrame(city_links(rhythm_removed(g, cols, rhythm_slot(g)))).assign(design="daily rhythm removed (check)")
    city_r.to_csv(out / "city_links_rhythm.csv", index=False)
    print("\nCITY LEVEL, daily rhythm removed (check: every series minus its mean of the same day type and hour on the other days)")
    print(city_r.round(3).to_string(index=False), flush=True)
    rows = []
    for label, modes in [("all modes", None), ("tram+metro", ["tram", "metro"]), ("bus", ["bus"])]:
        panel = station_panel(pt, bikes, modes)
        rows += station_links(panel, label)
        rows += station_links(zone_panel(panel), label + " (1 km zones)")
    stn = pd.DataFrame(rows)
    stn.to_csv(out / "station_links.csv", index=False)
    print("\nSTATION LEVEL (rentals at a station vs delay of vehicles within 300 m)")
    print(stn.round(4).to_string(index=False))
    (out / "summary.json").write_text(json.dumps({"days": [days[0], days[-1]], "quarters": len(g)}, indent=2))


if __name__ == "__main__":
    main()
