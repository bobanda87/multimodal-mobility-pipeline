"""
Two more cross-modal links with a mechanism, tested without a model (same method as multimodal_links.py: the
series as they are, intervals by bootstrapping whole days).

  transfers  A late metro / tram / train makes the buses that wait for its passengers or share its crowd late.
             Hubs = every metro, tram or rail stop that has a bus stop within 300 m. Delay of the rail-bound vehicle
             at the hub at time t - k against the delay of the buses at the hub's bus stops at time t
             (k = 0 .. 60 minutes; k < 0: the bus leads). With the city-wide value of each 15 minutes removed as well,
             only what is special to this hub remains.
  flights    A late flight changes the load on the rail and bus connections of the airport. Delay of the flights of
             Oslo Gardermoen (OSL) per 30 minutes against the delay of rail and bus vehicles at stops within 3 km of
             the airport, at lags of -60 .. +120 minutes.

  PYTHONPATH=. .venv/bin/python -m prediction.mode_links_extra --data prediction/data --out prediction/results/links_extra
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from api import files
from prediction.multimodal_links import BBOX, BIN_S, corr_ci, demean, local_time, rhythm_removed, rhythm_slot
from prediction.s3db import connect

HUB_RADIUS_KM = 0.3
OSL = (60.1939, 11.1004)
OSL_RADIUS_KM = 3.0


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lon1 - lon2) * 111.32 * np.cos(np.radians(60)), (lat1 - lat2) * 111.32)


def transfers(data: str) -> pd.DataFrame:
    rows = duckdb.sql(f"""
        SELECT stop, mode, any_value(stop_lat) AS lat, any_value(stop_lon) AS lon, (aimed // {BIN_S})::BIGINT AS bin,
               sum(target) AS s, count(*) AS n
        FROM read_parquet('{data}/features_*.parquet')
        WHERE horizon_s = 300 AND {BBOX} AND mode IN ('metro', 'tram', 'rail', 'bus') GROUP BY 1, 2, 5""").df()
    kind = rows.groupby("stop").apply(lambda g: g.groupby("mode")["n"].sum().idxmax(), include_groups=False).rename("kind")
    pos = rows.drop_duplicates("stop").set_index("stop")[["lat", "lon"]].join(kind)
    hubs, buses = pos[pos["kind"].isin(["metro", "tram", "rail"])], pos[pos["kind"] == "bus"]
    d = km(hubs["lat"].values[:, None], hubs["lon"].values[:, None], buses["lat"].values[None, :], buses["lon"].values[None, :])
    i, j = np.nonzero(d <= HUB_RADIUS_KM)
    pairs = pd.DataFrame({"hub": hubs.index.values[i], "bus_stop": buses.index.values[j], "hub_kind": hubs["kind"].values[i]})
    print(f"hubs with a bus stop within {HUB_RADIUS_KM * 1000:.0f} m: {pairs['hub'].nunique()} "
          f"({pairs.groupby('hub_kind')['hub'].nunique().to_dict()}), bus stops {pairs['bus_stop'].nunique()}", flush=True)
    src = rows[rows["mode"].isin(["metro", "tram", "rail"])].groupby(["stop", "bin"]).agg(s=("s", "sum"), n=("n", "sum")).reset_index()
    src = src.rename(columns={"stop": "hub", "s": "s_src", "n": "n_src"})
    dst = rows[rows["mode"] == "bus"].rename(columns={"stop": "bus_stop"})[["bus_stop", "bin", "s", "n"]]
    dst = dst.merge(pairs[["hub", "bus_stop"]], on="bus_stop").groupby(["hub", "bin"]).agg(s_dst=("s", "sum"), n_dst=("n", "sum")).reset_index()
    p = src.merge(dst, on=["hub", "bin"])
    p = p[(p["n_src"] >= 1) & (p["n_dst"] >= 3)]
    p["src"], p["dst"] = p["s_src"] / p["n_src"], p["s_dst"] / p["n_dst"]
    p = p.merge(pairs.drop_duplicates("hub")[["hub", "hub_kind"]], on="hub")
    return p.join(local_time(p["bin"] * BIN_S))


def transfer_links(p: pd.DataFrame) -> pd.DataFrame:
    out = []
    for kind in ["all", "metro", "tram", "rail"]:
        q = (p if kind == "all" else p[p["hub_kind"] == kind]).reset_index(drop=True)
        if len(q) < 2000:
            continue
        within = demean(q, ["src", "dst"], ["hub"])
        local = demean(within, ["src", "dst"], ["bin"])
        for design, d in [("within hub", within), ("local difference", local)]:
            for lag in range(-4, 5):  # lag > 0: the rail-bound vehicle's delay is read `lag` quarters of an hour BEFORE the buses'
                s = d.assign(bin=d["bin"] + lag)[["hub", "bin", "src"]]
                m = d[["hub", "bin", "dst", "day"]].merge(s, on=["hub", "bin"])
                out.append({"hubs_of": kind, "design": design, "rail_leads_bus_by_min": lag * 15,
                            **corr_ci(m["src"].values, m["dst"].values, m["day"].values)})
    return pd.DataFrame(out)


def osl_flights(days: list[str], cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    a = datetime.fromisoformat(days[0]).replace(tzinfo=timezone.utc)
    b = datetime.fromisoformat(days[-1]).replace(tzinfo=timezone.utc).replace(hour=23, minute=59)
    listed = ",".join(f"'{f}'" for f in files.normalized_files("avinor", a, b))
    df = connect().execute(f"""
        SELECT flight_id, schedule_time, metric_name AS kind, arg_max(delay_minutes, timestamp) AS delay_min
        FROM read_parquet([{listed}], union_by_name=true) WHERE airport = 'OSL' AND delay_minutes IS NOT NULL
        GROUP BY flight_id, schedule_time, metric_name""").df()
    df["sched"] = pd.to_datetime(df["schedule_time"], utc=True).astype("int64") // 10**9
    df.to_parquet(cache)
    return df


def flight_links(data: str, flights: pd.DataFrame, rhythm: bool = False) -> pd.DataFrame:
    """rhythm=True (check, not the main design): every series minus its mean of the same day type and half hour on the other days."""
    bin30 = 1800
    pt = duckdb.sql(f"""
        SELECT mode, (aimed // {bin30})::BIGINT AS b, avg(target) AS delay, count(*) AS n
        FROM read_parquet('{data}/features_*.parquet')
        WHERE horizon_s = 300 AND mode IN ('rail', 'bus')
          AND sqrt(pow((stop_lon - {OSL[1]}) * 111.32 * cos(radians(60)), 2) + pow((stop_lat - {OSL[0]}) * 111.32, 2)) <= {OSL_RADIUS_KM}
        GROUP BY 1, 2""").df()
    fl = flights.assign(b=(flights["sched"] // bin30).astype("int64")).groupby("b").agg(
        flight_delay=("delay_min", "mean"), flights=("delay_min", "size"), late_share=("delay_min", lambda x: (x > 15).mean())).reset_index()
    out = []
    for mode in ["rail", "bus"]:
        g = pt[(pt["mode"] == mode) & (pt["n"] >= 5)].merge(fl[fl["flights"] >= 3], on="b").reset_index(drop=True)
        t = local_time(g["b"] * bin30)
        g = g.join(t)
        d = rhythm_removed(g, ["delay", "flight_delay", "late_share"], rhythm_slot(g, half_hour=True)) if rhythm else g
        for lag in range(-2, 5):  # lag > 0: the vehicles are read `lag` half hours after the flights
            ptd = pd.DataFrame({"b": g["b"] - lag, "p": d["delay"].values})
            m = d[["b", "flight_delay", "late_share", "day"]].merge(ptd, on="b")
            for var in ["flight_delay", "late_share"]:
                out.append({"mode": mode, "flight_measure": var, "pt_follows_flights_by_min": lag * 30,
                            **corr_ci(m[var].values, m["p"].values, m["day"].values)})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/links_extra")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    t = transfer_links(transfers(args.data))
    t.to_csv(out / "transfer_links.csv", index=False)
    print("\nTRANSFERS: delay of the rail-bound vehicle at a hub vs delay of the buses within 300 m")
    print(t.round(4).to_string(index=False), flush=True)
    f = flight_links(args.data, osl_flights(days, Path(args.data) / "osl_flights.parquet"))
    f.to_csv(out / "flight_links.csv", index=False)
    print("\nFLIGHTS: delay of OSL flights vs delay of rail and buses within 3 km of the airport")
    print(f.round(4).to_string(index=False))
    fr = flight_links(args.data, osl_flights(days, Path(args.data) / "osl_flights.parquet"), rhythm=True).assign(design="daily rhythm removed (check)")
    fr.to_csv(out / "flight_links_rhythm.csv", index=False)
    print("\nFLIGHTS, daily rhythm removed (check)")
    print(fr.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
