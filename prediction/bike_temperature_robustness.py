"""
Temperature and bikes in use in the four winter windows of the static study: why does the sign change between weeks?

The static study correlates the raw series: road temperature against bikes in use is +0.47 in W-A1 and -0.73 in W-A2.
Here the same pair is correlated in several ways, per window and pooled, to see which of the numbers is a link between
the two series and which only a trend or an outlier:

  minute               raw minute series, as in the static study
  30 min               30-minute means (one bin per row)
  spearman             ranks instead of values (no weight to outliers)
  log1p bikes          log(1 + bikes in use)
  winsorised           both series cut at their 1st and 99th percentile
  day level removed    the mean of each day removed from both (only what moves within a day)
  first difference     change from one 30-minute bin to the next (consecutive bins only)

Every interval is a 95% bootstrap over whole days. The windows hold few days (8 each) and bikes are only logged on part of
the days of W-A1 and W-A2, so the intervals are wide. Pooled = the series of the four windows, each centred on its own mean.
The air temperature is the mean of the stations within 25 km of OSL (the cache of avinor_weather_links.py), a proxy for Oslo.

  PYTHONPATH=. .venv/bin/python -m prediction.bike_temperature_robustness --out prediction/results/bike_temperature
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prediction.multimodal_links import corr_ci

COMBINED = Path("prediction/data/winter_combined.parquet")
WEATHER = Path("prediction/data/winter_weather_osl_raw.parquet")
BIN = 1800
N_BOOT = 5000


def epoch_s(ts: pd.Series) -> np.ndarray:
    return ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_parquet(COMBINED)
    d["window"] = d["window"].str.split(" ").str[0]
    d = d.dropna(subset=["bikes_in_use", "road_temperature"]).copy()
    d["b"] = epoch_s(d["minute"]) // BIN
    thirty = d.groupby(["window", "b"]).agg(T=("road_temperature", "mean"), B=("bikes_in_use", "mean"), n=("minute", "size")).reset_index()
    w = pd.read_parquet(WEATHER)
    air = w.groupby("b")["air_temperature"].mean().rename("T_air").reset_index()
    thirty = thirty.merge(air, on="b", how="left")
    t = pd.to_datetime(thirty["b"] * BIN, unit="s", utc=True).dt.tz_convert("Europe/Oslo")
    thirty["day"] = t.dt.strftime("%Y-%m-%d")
    thirty["hour"] = t.dt.hour
    thirty["daytype"] = np.where(t.dt.dayofweek >= 5, "weekend", "weekday")
    return d, thirty


def winsor(s: pd.Series) -> pd.Series:
    lo, hi = s.quantile([0.01, 0.99])
    return s.clip(lo, hi)


def variants(g: pd.DataFrame, tcol: str) -> dict[str, pd.DataFrame]:
    """The (x, y, day) series of each variant for one window."""
    g = g.dropna(subset=[tcol, "B"]).sort_values("b").reset_index(drop=True)
    x, y = g[tcol], g["B"]
    out = {"30 min": (x, y), "spearman": (x.rank(), y.rank()), "log1p bikes": (x, np.log1p(y)), "winsorised": (winsor(x), winsor(y))}
    byday = g.groupby("day")
    out["day level removed"] = (x - byday[tcol].transform("mean"), y - byday["B"].transform("mean"))
    consecutive = g["b"].diff() == 1
    out["first difference"] = (x.diff()[consecutive], y.diff()[consecutive])
    return {k: pd.DataFrame({"x": a, "y": b, "day": g["day"]}).dropna() for k, (a, b) in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="prediction/results/bike_temperature")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    minute, thirty = load()
    rows = []

    def add(window, tname, variant, df):
        if len(df) < 30:
            rows.append({"window": window, "temperature": tname, "variant": variant, "n": len(df), "days": int(df["day"].nunique())})
            return
        rows.append({"window": window, "temperature": tname, "variant": variant, "n": len(df), "days": int(df["day"].nunique()),
                     **corr_ci(df["x"].values, df["y"].values, df["day"].values, n_boot=N_BOOT)})

    for tname, tcol in [("road", "T"), ("air (near OSL)", "T_air")]:
        pooled = {}
        for win, g in thirty.groupby("window"):
            if tname == "road":
                m = minute[minute["window"] == win]
                day = pd.to_datetime(m["minute"]).dt.tz_convert("Europe/Oslo").dt.strftime("%Y-%m-%d")
                add(win, tname, "minute", pd.DataFrame({"x": m["road_temperature"].values, "y": m["bikes_in_use"].values, "day": day.values}))
            for name, df in variants(g, tcol).items():
                add(win, tname, name, df)
                c = df.assign(x=df["x"] - df["x"].mean(), y=df["y"] - df["y"].mean())  # each window centred on its own mean
                pooled.setdefault(name, []).append(c)
        for name, parts in pooled.items():
            add("pooled", tname, name, pd.concat(parts, ignore_index=True))
    res = pd.DataFrame(rows)
    res.to_csv(out / "bike_temperature.csv", index=False)
    pd.set_option("display.width", 220)
    for tname in ["road", "air (near OSL)"]:
        t = res[res["temperature"] == tname]
        print(f"\nTEMPERATURE: {tname}  (r [95% interval over days]; n bins)")
        wide = t.assign(txt=t.apply(lambda r: f"{r['r']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}] n={r['n']}" if pd.notna(r.get("r")) else f"n={r['n']}", axis=1))
        print(wide.pivot(index="variant", columns="window", values="txt").reindex(
            ["minute", "30 min", "spearman", "log1p bikes", "winsorised", "day level removed", "first difference"]).to_string())


if __name__ == "__main__":
    main()
