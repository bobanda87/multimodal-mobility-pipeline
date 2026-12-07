"""
The other direction: forecast the bike rentals of a station in the next 15 minutes from the other modes.

Target: rentals (drops of bikes available) at a station in the 15-minute bin after the one the features describe, so
everything used is known at the end of the bin it describes. Models (LightGBM, Poisson loss), trained on the earlier
days and tested on the later days, which include the first rainy ones:

  base      station (position, capacity), clock (hour, weekday, minute of the day), own rentals of the last
            15 / 30 / 60 minutes, bikes available now, rentals of the whole city in the last 15 minutes
  +weather  precipitation, temperature, wind of Oslo in the bin
  +delay    public transport delay (`last_delay`) of the vehicles within 300 m of the station, and of the city
  +traffic  road congestion of Oslo in the bin
  +all

Baseline without a model: the mean of the same station in the same hour of the week on the training days.

  PYTHONPATH=. .venv/bin/python -m prediction.bike_demand --data prediction/data --holdout-from 2026-11-28
"""
import argparse
import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from prediction.multimodal_links import BBOX, BIN_S, STATION_FILE, STATION_RADIUS_KM, local_time

GROUPS = {
    "base": ["lat", "lon", "capacity", "hour", "dow", "minute_of_day", "dep_l1", "dep_l2", "dep_l4", "bikes", "city_dep_l1"],
    "weather": ["precip", "temp", "wind", "precip_l4"],
    "delay": ["pt_delay", "city_delay"],
    "traffic": ["tt"],
}
CONFIGS = {"base": ["base"], "+weather": ["base", "weather"], "+delay": ["base", "delay"], "+traffic": ["base", "traffic"],
           "+all": ["base", "weather", "delay", "traffic"]}
PARAMS = dict(objective="poisson", learning_rate=0.05, n_estimators=1500, num_leaves=63, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=6, random_state=0)


def city_bins(data: str) -> pd.DataFrame:
    """Weather, congestion and delay of Oslo per 15 minutes of prediction time (all known when the bin ends)."""
    d = duckdb.sql(f"""
        SELECT (t_pred // {BIN_S})::BIGINT AS tb,
               avg(CASE WHEN wx_dist_km <= 15 AND wx_age_s <= 7200 AND wx_precip <= 50 THEN wx_precip END) AS precip,
               avg(CASE WHEN wx_dist_km <= 15 AND wx_age_s <= 7200 AND wx_air_temp > -30 THEN wx_air_temp END) AS temp,
               avg(CASE WHEN wx_dist_km <= 15 AND wx_age_s <= 7200 AND wx_wind < 40 THEN wx_wind END) AS wind,
               avg(CASE WHEN mode IN ('bus','tram') AND tt_dist_m <= 300 THEN tt_ratio END) AS tt,
               avg(CASE WHEN mode IN ('bus','tram') THEN last_delay END) AS city_delay
        FROM read_parquet('{data}/features_*.parquet') WHERE horizon_s = 300 AND {BBOX} GROUP BY 1""").df()
    return d.set_index("tb").sort_index()


def station_delay(data: str) -> pd.DataFrame:
    """Mean last_delay of the vehicles within 300 m of each station, per 15 minutes of prediction time."""
    rows = duckdb.sql(f"""
        SELECT stop, any_value(stop_lat) AS lat, any_value(stop_lon) AS lon, (t_pred // {BIN_S})::BIGINT AS tb,
               sum(last_delay) AS s, count(last_delay) AS n
        FROM read_parquet('{data}/features_*.parquet') WHERE horizon_s = 300 AND {BBOX} GROUP BY stop, tb""").df()
    st = pd.read_parquet(STATION_FILE)[["station_id", "lat", "lon"]]
    st["station_id"] = st["station_id"].astype(str)
    stops = rows.drop_duplicates("stop")[["stop", "lat", "lon"]]
    cos = np.cos(np.radians(60))
    dx = (stops["lon"].values[:, None] - st["lon"].values[None, :]) * 111.32 * cos
    dy = (stops["lat"].values[:, None] - st["lat"].values[None, :]) * 111.32
    i, j = np.nonzero(np.hypot(dx, dy) <= STATION_RADIUS_KM)
    near = pd.DataFrame({"stop": stops["stop"].values[i], "station": st["station_id"].values[j]})
    m = rows.merge(near, on="stop").groupby(["station", "tb"]).agg(s=("s", "sum"), n=("n", "sum")).reset_index()
    m = m[m["n"] >= 3]
    m["pt_delay"] = m["s"] / m["n"]
    return m[["station", "tb", "pt_delay"]]


def build_panel(data: str, bikes: pd.DataFrame) -> pd.DataFrame:
    st = pd.read_parquet(STATION_FILE)[["station_id", "lat", "lon", "capacity"]].rename(columns={"station_id": "station"})
    st["station"] = st["station"].astype(str)
    b = bikes.assign(station=bikes["station"].astype(str), tb=bikes["bin"] // BIN_S)
    b = b[b["n5"] == 3].sort_values(["station", "tb"])
    full = b[["station", "tb", "dep", "bikes"]].copy()
    ix = full.set_index(["station", "tb"])["dep"]
    full["dep_l1"] = full["dep"]  # the bin the features describe; the target is the next one
    for back, name in [(1, "dep_l2"), (3, "dep_l4")]:
        full[name] = ix.reindex(pd.MultiIndex.from_arrays([full["station"], full["tb"] - back])).values
    full["target"] = ix.reindex(pd.MultiIndex.from_arrays([full["station"], full["tb"] + 1])).values
    full = full.dropna(subset=["target", "dep_l1"])
    city_dep = b.groupby("tb")["dep"].sum()
    full["city_dep_l1"] = full["tb"].map(city_dep)
    full = full.merge(st, on="station")
    cb = city_bins(data)
    full = full.join(cb[["precip", "temp", "wind", "tt", "city_delay"]], on="tb")
    full["precip_l4"] = full["tb"].map(cb["precip"].rolling(4, min_periods=1).mean())
    full = full.merge(station_delay(data), on=["station", "tb"], how="left")
    t = local_time(((full["tb"] + 1) * BIN_S))  # the clock of the bin that is forecast
    t.index = full.index
    full["hour"] = (t["how"] % 24).values
    full["dow"] = (t["how"] // 24).values
    full["minute_of_day"] = (t["qow"] % 96).values * 15
    full["day"] = t["day"].values
    full["how"] = t["how"].values
    return full.reset_index(drop=True)


def poisson_dev(y, mu):
    mu = np.clip(mu, 1e-6, None)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y / mu, 1.0)), 0.0)
    return float(2 * (t - (y - mu)).mean())


def cluster_ci(df: pd.DataFrame, e_a: np.ndarray, e_b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Difference of mean absolute errors (a minus b) with a 95% interval, resampling whole stations."""
    g = pd.DataFrame({"k": df["station"].values, "d": e_a - e_b}).groupby("k")["d"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boot = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return float(s.sum() / c.sum()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/bike_demand")
    ap.add_argument("--holdout-from", default="2026-11-28")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bikes = pd.read_parquet(Path(args.data) / "bike_15min.parquet")
    panel = build_panel(args.data, bikes)
    test = panel[panel["day"] >= args.holdout_from].reset_index(drop=True)
    rest = panel[panel["day"] < args.holdout_from].sort_values("tb").reset_index(drop=True)
    cut = int(len(rest) * 0.85)
    tr, va = rest.iloc[:cut], rest.iloc[cut:]
    print(f"panel {len(panel)} rows; train {len(tr)}, val {len(va)}, test {len(test)}; mean rentals per station-quarter "
          f"{panel['target'].mean():.3f}", flush=True)
    y = test["target"].values
    seasonal = test.merge(rest.groupby(["station", "how"])["target"].mean().rename("mu").reset_index(), on=["station", "how"], how="left")["mu"]
    seasonal = seasonal.fillna(rest["target"].mean()).values
    preds = {"seasonal mean (no model)": seasonal}
    for name, groups in CONFIGS.items():
        cols = [c for g in groups for c in GROUPS[g]]
        m = lgb.LGBMRegressor(**PARAMS)
        m.fit(tr[cols], tr["target"], eval_set=[(va[cols], va["target"])], callbacks=[lgb.early_stopping(50, verbose=False)])
        preds[name] = m.predict(test[cols])
        print(f"{name}: iterations {m.best_iteration_}", flush=True)
    rainy = (test["precip"] > 0.3).values
    rows = []
    for label, mask in [("all test rows", np.ones(len(test), bool)), ("rain in the last bin (>0.3 mm)", rainy),
                        ("dry", (test["precip"] == 0).values)]:
        sub = test[mask].reset_index(drop=True)
        base_err = np.abs(preds["base"][mask] - y[mask])
        for name, p in preds.items():
            e = np.abs(p[mask] - y[mask])
            row = {"rows": label, "n": int(mask.sum()), "model": name, "mae": float(e.mean()),
                   "poisson_deviance": poisson_dev(y[mask], p[mask])}
            if name not in ("base", "seasonal mean (no model)"):
                row["mae_vs_base"], row["lo"], row["hi"] = cluster_ci(sub, e, base_err)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "bike_demand.csv", index=False)
    # one station in 15 minutes is mostly 0 or 1 rentals; the sum over the city is not: judge the models there too
    city = test.assign(**{f"p_{k}": v for k, v in preds.items()}, y=y).groupby("tb").agg(
        y=("y", "sum"), precip=("precip", "mean"), **{f"p_{k}": (f"p_{k}", "sum") for k in preds})
    city_rows = []
    for label, m in [("all quarters", np.ones(len(city), bool)), ("rain (>0.3 mm)", (city["precip"] > 0.3).values),
                     ("dry", (city["precip"] == 0).values)]:
        c = city[m]
        for k in preds:
            city_rows.append({"quarters": label, "n": int(m.sum()), "model": k, "mean_rentals": float(c["y"].mean()),
                              "mae": float((c[f"p_{k}"] - c["y"]).abs().mean()),
                              "relative_mae_pct": float(100 * (c[f"p_{k}"] - c["y"]).abs().mean() / c["y"].mean()),
                              "bias_pct": float(100 * (c[f"p_{k}"].sum() - c["y"].sum()) / c["y"].sum())})
    city_t = pd.DataFrame(city_rows)
    city_t.to_csv(out / "bike_demand_city.csv", index=False)
    print("\nCITY TOTAL per 15 minutes (sum over stations)")
    print(city_t.round(2).to_string(index=False))
    bins = pd.cut(test["precip"], [-0.01, 0, 0.3, 1, 100], labels=["0", "0-0.3", "0.3-1", ">1"])
    bias = pd.DataFrame({"precip": bins, "actual": y, **{k: v for k, v in preds.items() if k in ("base", "+weather")}}).groupby("precip", observed=True).mean()
    bias["base_over_actual_pct"] = 100 * (bias["base"] / bias["actual"] - 1)
    bias["weather_over_actual_pct"] = 100 * (bias["+weather"] / bias["actual"] - 1)
    bias.to_csv(out / "bike_demand_bias_by_rain.csv")
    print("\nMEAN RENTALS PER STATION-QUARTER by rain, actual vs prediction without and with weather")
    print(bias.round(4).to_string())
    print(table.round(4).to_string(index=False))
    (out / "summary.json").write_text(json.dumps({"holdout_from": args.holdout_from, "rows": {"train": len(tr), "val": len(va), "test": len(test)}}, indent=2))


if __name__ == "__main__":
    main()
