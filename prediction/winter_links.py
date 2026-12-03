"""
Frost in the static study's winter data, and why snow and ice cannot be tested with it.

The static study (four one-week windows: 20 Dec 2025 - 4 Jan 2026, 31 Jan - 7 Feb, 7 - 14 Mar 2026) has minute series for
Oslo, but in these windows only the road temperature is filled: precipitation, air temperature and wind are empty (the
old normalisation did not keep them), the road travel time is one constant (347.4 s) and the mean delay has outliers up
to 245,000 s. Snow and ice (road temperature near 0 with precipitation) therefore need either a re-normalisation of the
raw weather files of those days (it rewrites shared S3 files, not done here) or a winter of the new pipeline.

What can be asked: does a road at or below freezing change the number of bikes in use, the number of public transport
vehicles reporting, or the delay (clipped to 0 .. 30 min), compared with a warmer road at the same hour of the day?
Everything is averaged to 30 minutes, the mean of its (daytype, hour) cell and of its window is removed, and the
interval comes from bootstrapping whole days.

  PYTHONPATH=. .venv/bin/python -m prediction.winter_links --out prediction/results/winter
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from analysis.analyze_weather_impact import PERIODS_WA1_WA2_WB_WC, analyze_weather_impact
from prediction.multimodal_links import corr_ci

OUTCOMES = ["mean_delay_sec", "bikes_in_use", "public_transport_activity"]
CACHE = Path("prediction/data/winter_combined.parquet")


def load() -> pd.DataFrame:
    if not CACHE.exists():
        frames = []
        for p in PERIODS_WA1_WA2_WB_WC:
            r = analyze_weather_impact(start_date=p["start_date"], end_date=p["end_date"], read_from_s3=True)
            frames.append(r["combined_df"].with_columns(pl.lit(p["name"].split(" ")[0]).alias("window")))
        pl.concat(frames, how="diagonal_relaxed").write_parquet(CACHE)
    return pl.read_parquet(CACHE).to_pandas()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(df["minute"], utc=True).dt.tz_convert("Europe/Oslo")
    df = df.assign(t=t, day=t.dt.strftime("%Y-%m-%d"), hour=t.dt.hour,
                   daytype=np.where(t.dt.dayofweek < 5, "weekday", t.dt.day_name()),
                   half=(t.dt.floor("30min")))
    df["mean_delay_sec"] = df["mean_delay_sec"].clip(0, 1800)
    cols = ["road_temperature"] + OUTCOMES
    g = df.groupby(["window", "half"]).agg({c: "mean" for c in cols if c in df}).reset_index()
    t2 = g["half"].dt
    g["day"], g["hour"] = t2.strftime("%Y-%m-%d"), t2.hour
    g["daytype"] = np.where(t2.dayofweek < 5, "weekday", t2.day_name())
    g = g[g["road_temperature"].notna()].reset_index(drop=True)
    g["condition"] = np.select([g["road_temperature"] <= -5, g["road_temperature"] <= 0.5],
                               ["hard frost (road <= -5 C)", "frost (road -5..0.5 C)"], default="reference (road > 0.5 C)")
    return g


def residuals(g: pd.DataFrame) -> pd.DataFrame:
    out = g.copy()
    for c in OUTCOMES + ["road_temperature"]:
        if c in out:
            out[c] = out[c] - out.groupby(["daytype", "hour"])[c].transform("mean")
            out[c] = out[c] - out.groupby("window")[c].transform("mean")
    return out


def effect_ci(res: pd.DataFrame, mask: np.ndarray, ref: np.ndarray, y: str, n_boot: int = 500, seed: int = 0):
    """Mean of the residual in the condition minus the mean in the reference, resampling whole days."""
    ok = res[y].notna().values
    a, b = mask & ok, ref & ok
    if a.sum() < 20 or b.sum() < 20:
        return None
    d = pd.DataFrame({"day": res["day"], "ya": np.where(a, res[y], 0.0), "na": a.astype(float),
                      "yb": np.where(b, res[y], 0.0), "nb": b.astype(float)}).groupby("day").sum()
    m = d.values
    f = lambda s: s[0] / s[1] - s[2] / s[3]
    rng = np.random.default_rng(seed)
    boot = [f(m[rng.integers(0, len(m), len(m))].sum(axis=0)) for _ in range(n_boot)]
    return float(f(m.sum(axis=0))), float(np.nanquantile(boot, 0.025)), float(np.nanquantile(boot, 0.975)), int(a.sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="prediction/results/winter")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    g = prepare(load())
    res = residuals(g)
    print(f"{len(g)} half hours in {g['window'].nunique()} windows, {g['day'].nunique()} days; "
          f"conditions: {g['condition'].value_counts().to_dict()}", flush=True)
    ref = (g["condition"] == "reference (road > 0.5 C)").values
    rows = []
    for cond in ["frost (road -5..0.5 C)", "hard frost (road <= -5 C)"]:
        for y in OUTCOMES:
            e = effect_ci(res, (g["condition"] == cond).values, ref, y)
            if e:
                rows.append({"condition": cond, "outcome": y, "effect_vs_reference": e[0], "lo": e[1], "hi": e[2], "half_hours": e[3],
                             "reference_mean": float(g.loc[ref, y].mean())})
    effects = pd.DataFrame(rows)
    effects.to_csv(out / "condition_effects.csv", index=False)
    print("\nEFFECT OF A CONDITION (residual after daytype x hour and window; difference to the reference)")
    print(effects.round(3).to_string(index=False))
    cor = []
    for x in ["road_temperature"]:
        for y in OUTCOMES:
            if y in res:
                cor.append({"x": x, "y": y, **corr_ci(res[x].values.astype(float), res[y].values.astype(float), res["day"].values)})
    cor = pd.DataFrame(cor)
    cor.to_csv(out / "correlations.csv", index=False)
    print("\nCORRELATION of the residuals")
    print(cor.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
