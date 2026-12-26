"""
How do the modes move together, and how does the weather act, in each regime? (hypotheses H4 and H3)

Oslo, 15-minute panel (features_*.parquet, horizon 300 s, Oslo box): the mean delay of buses, trams, metro and trains, the
mean precipitation / air temperature / wind, and the bike rentals (drops of available bikes, all stations).
Regimes: weekday rush hours (7-9, 15-17), weekday other hours (6-22), weekend (6-22), and rain / dry.

  comovement   correlation of the delays of every pair of modes in each regime, raw (the link as it is, shared
               rhythm and shared causes included).
  weather      the effect of rain (>= 0.1 mm/h) and of freezing air (<= 0.5 C) on the delay of each mode and on bike
               rentals, per regime: difference to the other bins of the same regime, bootstrap over days.

The raw numbers are the main design (comovement.csv, weather_by_regime.csv; FDR and equivalence read only these). Check,
not the main design: the same with the daily rhythm removed from the delays and rentals (each minus its mean of the same
day type and hour on the other days; the weather that defines a condition is left raw): *_rhythm.csv.

  PYTHONPATH=. .venv/bin/python -m prediction.mode_regimes --data prediction/data --out prediction/results/mode_regimes
"""
import argparse
from itertools import combinations
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from prediction.multimodal_links import BBOX, BIN_S, corr_ci, load_bikes, local_time, rhythm_removed, rhythm_slot
from prediction.winter_links import effect_ci

MODES = ["bus", "tram", "metro", "rail"]


def panel(data: str, days: list[str]) -> pd.DataFrame:
    rows = duckdb.sql(f"""
        SELECT (aimed // {BIN_S})::BIGINT AS bin, mode, avg(target) AS delay, count(*) AS n,
               avg(CASE WHEN wx_dist_km <= 15 AND wx_age_s <= 7200 AND wx_precip <= 50 THEN wx_precip END) AS precip,
               avg(CASE WHEN wx_dist_km <= 15 AND wx_age_s <= 7200 AND wx_air_temp > -30 THEN wx_air_temp END) AS temp
        FROM read_parquet('{data}/features_*.parquet') WHERE horizon_s = 300 AND {BBOX} AND mode IN ('bus','tram','metro','rail')
          AND abs(target) < 3600 GROUP BY 1, 2""").df()
    wide = rows.pivot(index="bin", columns="mode", values="delay")
    n = rows.pivot(index="bin", columns="mode", values="n")
    for m in MODES:
        if m in wide:
            wide[m] = wide[m].where(n[m] >= (5 if m == "rail" else 15))
    wx = rows.groupby("bin")[["precip", "temp"]].mean()
    bikes = load_bikes(days, Path(data) / "bike_15min.parquet").assign(bin=lambda b: b["bin"] // BIN_S).groupby("bin").agg(
        rentals=("dep", "sum"), stations=("station", "nunique"))
    g = wide.join(wx).join(bikes, how="left").reset_index()
    g.loc[g["stations"].fillna(0) < 150, "rentals"] = np.nan
    return g.join(local_time(g["bin"] * BIN_S)).assign(hour=lambda x: (x["how"] % 24), dow=lambda x: x["how"] // 24)


def regime_masks(g: pd.DataFrame) -> dict[str, np.ndarray]:
    weekday = g["dow"] < 5
    rush = weekday & (g["hour"].between(7, 9) | g["hour"].between(15, 17))
    day = g["hour"].between(6, 21)
    return {"all": np.ones(len(g), bool), "weekday rush": rush.values, "weekday other (6-22)": (weekday & ~rush & day).values,
            "weekend (6-22)": (~weekday & day).values, "rain": (g["precip"] >= 0.1).values, "dry": (g["precip"] < 0.1).values}


def comovement(g: pd.DataFrame, design: str = "raw") -> pd.DataFrame:
    modes = [m for m in MODES if m in g]
    rows = []
    for regime, mask in regime_masks(g).items():
        for a, b in combinations(modes, 2):
            f = g[mask]
            rows.append({"regime": regime, "pair": f"{a} - {b}", "design": design, **corr_ci(f[a].values, f[b].values, f["day"].values)})
    return pd.DataFrame(rows)


def weather(g: pd.DataFrame) -> pd.DataFrame:
    outcomes = [m for m in MODES if m in g] + ["rentals"]
    d = g
    conds = {"rain (>= 0.1 mm/h)": (g["precip"] >= 0.1).values, "freezing air (<= 0.5 C)": (g["temp"] <= 0.5).values}
    rows = []
    for regime, rm in regime_masks(g).items():
        if regime in ("rain", "dry"):
            continue
        for cname, c in conds.items():
            m, ref = c & rm, ~c & rm & g["precip"].notna().values
            for y in outcomes:
                e = effect_ci(d, m, ref, y)
                if e:
                    rows.append({"regime": regime, "condition": cname, "outcome": y, "effect": e[0], "lo": e[1], "hi": e[2], "lo90": e[4], "hi90": e[5], "bins": e[3],
                                 "reference_mean": float(g.loc[ref & g[y].notna().values, y].mean())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/mode_regimes")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    g = panel(args.data, days)
    print(f"{len(g)} 15-minute bins, {g['day'].nunique()} days; bins with data per mode: "
          f"{ {m: int(g[m].notna().sum()) for m in MODES if m in g} }", flush=True)
    c = comovement(g)
    c.to_csv(out / "comovement.csv", index=False)
    print("\nCOMOVEMENT of delays between modes")
    print(c.pivot_table(index=["regime", "pair"], columns="design", values="r").round(3).to_string(), flush=True)
    w = weather(g)
    w.to_csv(out / "weather_by_regime.csv", index=False)
    print("\nWEATHER EFFECT by regime (residual difference; seconds for delays, rentals per 15 min for rentals)")
    print(w.round(2).to_string(index=False))
    gr = rhythm_removed(g, [m for m in MODES if m in g] + ["rentals"], rhythm_slot(g))
    cr = comovement(gr, "daily rhythm removed (check)")
    cr.to_csv(out / "comovement_rhythm.csv", index=False)
    print("\nCOMOVEMENT, daily rhythm removed (check)")
    print(cr.pivot_table(index=["regime", "pair"], columns="design", values="r").round(3).to_string(), flush=True)
    wr = weather(gr).assign(design="daily rhythm removed (check)")
    wr.to_csv(out / "weather_by_regime_rhythm.csv", index=False)
    print("\nWEATHER EFFECT by regime, daily rhythm removed (check)")
    print(wr.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
