"""
Do delays in the city carry over to long-distance traffic (and to flights)?

All earlier link tests stayed inside Oslo. The collected SIRI data is national (Entur), so here:

  city      mean delay per 30 minutes of RUT buses, metro and trams inside the Oslo box
  far_rail  rail trips that span >= 100 km (regional / intercity trains), all stops of the trip
  far_bus   bus trips that span >= 100 km
  control   buses of Trondheim (AtB), a city with no physical connection to Oslo

The control is the point: weather, a national holiday or a strike delay everybody, so Oslo against ANY other place
shows some correlation. Only what Oslo explains beyond what Trondheim explains is a link. Series are used as they are,
intervals by bootstrapping whole days. Lags are in 30 minutes:
> 0 means the city leads (the far vehicle is read later).

The last part does the same for flights (raw, and with the daily rhythm removed as a check, city_to_flights_rhythm.csv): delay of departures and arrivals of Oslo Gardermoen (OSL) against the Oslo city
delay (city leads by 0 .. 2 h, flights lead by up to 1 h). The mechanism is weak (the same snow delays both), so a link
here is mostly shared cause.

  PYTHONPATH=. .venv/bin/python -m prediction.intercity_links --data prediction/data --out prediction/results/intercity
"""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from prediction.mode_links_extra import osl_flights
from prediction.multimodal_links import BBOX, corr_ci, local_time, rhythm_removed, rhythm_slot

BIN = 1800
FAR_KM = 100


def series(data: str) -> pd.DataFrame:
    return duckdb.sql(f"""
        WITH rows AS (
            SELECT trip_id, datasource, mode, target, aimed, stop_lat, stop_lon, line_ref FROM read_parquet('{data}/features_*.parquet')
            WHERE horizon_s = 300 AND abs(target) < 3600),
        span AS (SELECT trip_id, sqrt(pow((max(stop_lat) - min(stop_lat)) * 111.32, 2)
                                      + pow((max(stop_lon) - min(stop_lon)) * 55.7, 2)) AS km FROM rows GROUP BY trip_id)
        SELECT (aimed // {BIN})::BIGINT AS b,
               CASE WHEN datasource = 'RUT' AND mode IN ('bus', 'metro', 'tram') AND {BBOX} THEN 'city'
                    WHEN km >= {FAR_KM} AND mode = 'rail' THEN 'far_rail'
                    WHEN km >= {FAR_KM} AND mode = 'bus' THEN 'far_bus'
                    WHEN datasource = 'ATB' AND mode = 'bus' THEN 'control' END AS kind,
               avg(target) AS delay, count(*) AS n, count(DISTINCT trip_id) AS trips
        FROM rows JOIN span USING (trip_id) GROUP BY 1, 2 HAVING kind IS NOT NULL""").df()


def lagged(a: pd.DataFrame, b: pd.DataFrame, lag: int, xcol: str, ycol: str) -> dict:
    """Correlation of a at bin t with b at bin t + lag (a leads by lag bins)."""
    m = a[["b", xcol, "day"]].assign(b=a["b"] + lag).merge(b[["b", ycol]].rename(columns={ycol: "y"}), on="b")
    return corr_ci(m[xcol].values, m["y"].values, m["day"].values)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/intercity")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = series(args.data)
    print("bins and vehicles per series:\n", s.groupby("kind").agg(bins=("b", "size"), rows=("n", "sum"), trips=("trips", "sum")).to_string(), flush=True)
    wide = {}
    for k, g in s.groupby("kind"):
        g = g[g["n"] >= (20 if k == "city" else 3)].reset_index(drop=True)
        g = g.join(local_time(g["b"] * BIN))
        wide[k] = g
    rows = []
    for far in ["far_rail", "far_bus", "control"]:
        if far not in wide or "city" not in wide:
            continue
        for lag in range(-2, 5):
            rows.append({"city_vs": far, "city_leads_by_min": lag * 30, "bins": int(len(wide[far])),
                         **lagged(wide["city"], wide[far], lag, "delay", "delay")})
    res = pd.DataFrame(rows)
    res.to_csv(out / "city_to_far.csv", index=False)
    print("\nOSLO CITY DELAY vs far-distance rail / far bus / Trondheim control")
    print(res.round(3).to_string(index=False), flush=True)

    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    fl = osl_flights(days, Path(args.data) / "osl_flights.parquet")
    fl = fl.assign(b=(fl["sched"] // BIN).astype("int64")).groupby("b").agg(flight_delay=("delay_min", "mean"), flights=("delay_min", "size")).reset_index()
    fl = fl[fl["flights"] >= 3].reset_index(drop=True)
    fl = fl.join(local_time(fl["b"] * BIN))
    rows = []
    for lag in range(-2, 5):
        rows.append({"pair": "city -> flights", "city_leads_by_min": lag * 30, **lagged(wide["city"], fl, lag, "delay", "flight_delay")})
    fres = pd.DataFrame(rows)
    fres.to_csv(out / "city_to_flights.csv", index=False)
    print("\nOSLO CITY DELAY vs OSL flight delay")
    print(fres.round(3).to_string(index=False))
    # check, not the main design: both series minus their mean of the same day type and half hour on the other days
    cr = rhythm_removed(wide["city"], ["delay"], rhythm_slot(wide["city"], half_hour=True))
    fr = rhythm_removed(fl, ["flight_delay"], rhythm_slot(fl, half_hour=True))
    rows = [{"pair": "city -> flights | daily rhythm removed (check)", "city_leads_by_min": lag * 30, **lagged(cr, fr, lag, "delay", "flight_delay")}
            for lag in range(-2, 5)]
    rres = pd.DataFrame(rows)
    rres.to_csv(out / "city_to_flights_rhythm.csv", index=False)
    print("\nOSLO CITY DELAY vs OSL flight delay, daily rhythm removed (check)")
    print(rres.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
