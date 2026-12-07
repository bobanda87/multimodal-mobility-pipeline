"""
Where do weather, road traffic and bikes show a link to delays? (the question the plain ablation answers with "nowhere")

The ablation compares models on all rows. A source can still matter in a niche: heavy rain, frost, congested roads.
This trains the SIRI-only model and one model per added source on the earlier days and, on the later days (the
holdout), asks two things per condition bin (precipitation, temperature, wind, road congestion, bike station empty):

  1. Is the SIRI-only model biased there? bias = actual minus predicted delay in seconds, with a trip-level bootstrap
     interval. A bias that differs from zero and moves with the condition is information SIRI does not carry.
  2. Does the model with the extra source have a lower MAE there than SIRI-only (paired trip-level bootstrap)?

It also correlates, per (day, hour) cell, the mean bias of the SIRI-only model with the mean condition (Spearman, with
a permutation p-value): a city-level link that row-level noise can hide.

  PYTHONPATH=. .venv/bin/python -m prediction.niche_analysis --data prediction/data --out prediction/results/niche_2026-12-03
  # --holdout-from 2026-11-28 : first holdout day (default: the last 5 days)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from prediction import metrics, train
from prediction.split import split_by_time

SOURCES = {"weather": "siri+weather", "traffic": "siri+traffic", "bikes": "siri+bikes"}
MAX_TRAIN_ROWS, MAX_HOLD_ROWS = 4_000_000, 5_000_000
STATION_KM, MAX_WX_AGE_S = 15.0, 7200  # a weather reading counts only from a station near the stop, recent


def conditions(df: pd.DataFrame) -> dict[str, tuple[pd.Series, list[tuple[str, pd.Series]]]]:
    """name -> (value used for the cell correlation, [(bin label, row mask)])."""
    wx = (df["wx_dist_km"] <= STATION_KM) & (df["wx_age_s"] <= MAX_WX_AGE_S)
    precip = df["wx_precip"].where(wx & (df["wx_precip"] <= 50))
    temp = df["wx_air_temp"].where(wx & (df["wx_air_temp"] > -30))
    wind = df["wx_wind"].where(wx & (df["wx_wind"] < 40))
    road = df["mode"].isin(["bus", "tram"])
    tt = df["tt_ratio"].where(road & (df["tt_dist_m"] <= 300))
    bikes = df["bk_bikes"].where(df["bk_stations"].notna())

    def cut(x, edges, names):
        return [(f"{n} ({edges[i]}..{edges[i + 1]})", (x > edges[i]) & (x <= edges[i + 1]) if i else (x <= edges[1]))
                for i, n in enumerate(names)]
    return {
        "precip_mm": (precip, [("dry (0)", precip == 0), ("drizzle (0..0.5]", (precip > 0) & (precip <= 0.5)),
                               ("rain (0.5..2]", (precip > 0.5) & (precip <= 2)), ("heavy (>2)", precip > 2)]),
        "air_temp_c": (temp, cut(temp, [-99, -5, 0, 5, 99], ["hard frost", "frost", "cold", "mild"])),
        "wind_ms": (wind, cut(wind, [-1, 5, 10, 99], ["calm", "breeze", "strong"])),
        "road_congestion": (tt, cut(tt, [0, 1.1, 1.3, 1.6, 99], ["free", "slow", "congested", "jammed"])),
        "bike_station": (bikes, [("empty (0 bikes)", bikes == 0), ("low (1..3)", (bikes >= 1) & (bikes <= 3)),
                                 ("ok (>3)", bikes > 3)]),
    }


def cluster_bias(sub: pd.DataFrame, err: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean error with a 95% interval, resampling whole trips."""
    key = sub[metrics.TRIP_KEY].astype(str).agg("|".join, axis=1)
    g = pd.DataFrame({"k": key.values, "e": err}).groupby("k")["e"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):  # one resample at a time: with hundreds of thousands of trips a (n_boot x trips) matrix would not fit
        pick = rng.integers(0, len(s), len(s))
        boot[i] = s[pick].sum() / c[pick].sum()
    return float(s.sum() / c.sum()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def cell_correlation(df: pd.DataFrame, err: np.ndarray, value: pd.Series, min_rows: int = 2000, n_perm: int = 2000) -> dict:
    t = pd.DataFrame({"cell": df["local_date"] + "T" + df["hour"].astype(str).str.zfill(2), "e": err, "v": value.values})
    t = t[t["v"].notna()]
    cells = t.groupby("cell").agg(e=("e", "mean"), v=("v", "mean"), n=("e", "size"))
    cells = cells[cells["n"] >= min_rows]
    if len(cells) < 20 or cells["v"].nunique() < 3:
        return {"cells": len(cells)}
    rho = spearmanr(cells["v"], cells["e"])[0]
    rng = np.random.default_rng(0)
    perm = np.array([spearmanr(cells["v"], rng.permutation(cells["e"].values))[0] for _ in range(n_perm)])
    return {"cells": len(cells), "spearman": float(rho), "p_value": float((np.abs(perm) >= abs(rho)).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/niche")
    ap.add_argument("--holdout-from", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    hold_days = [d for d in days if d >= args.holdout_from] if args.holdout_from else days[-5:]
    train_days = [d for d in days if d not in hold_days]
    print(f"train days {train_days[0]}..{train_days[-1]} ({len(train_days)}), holdout {hold_days}", flush=True)
    df = train.load(args.data, [(train_days, MAX_TRAIN_ROWS), (hold_days, MAX_HOLD_ROWS)])
    df = df[df["exp_delay"].notna()].reset_index(drop=True)
    df["bk_bikes_delta"] = df["bk_bikes"] - df["bk_bikes_prev"]
    hold = df[df["local_date"].isin(hold_days)].reset_index(drop=True)
    rest = df[~df["local_date"].isin(hold_days)].reset_index(drop=True)
    embargo = int(min(3 * 3600, 0.05 * (rest["aimed"].max() - rest["aimed"].min())))
    tr, va, _, _ = split_by_time(rest, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
    print(f"rows: train {len(tr)}, val {len(va)}, holdout {len(hold)}", flush=True)

    preds = {"entur": hold["exp_delay"].values.astype(float)}
    for name in ["siri", *SOURCES.values()]:
        _, p, _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, train.CONFIGS[name])
        preds[name] = p
        print(f"{name}: MAE {np.abs(p - hold['target'].values).mean():.2f}", flush=True)

    actual = hold["target"].values
    err_siri = actual - preds["siri"]  # positive: the SIRI-only model predicts too little delay
    rows, cells = [], {}
    for cname, (value, bins) in conditions(hold).items():
        cells[cname] = cell_correlation(hold, err_siri, value)
        for label, mask in bins:
            m = mask.fillna(False).values
            if m.sum() < 5000:
                rows.append({"condition": cname, "bin": label, "rows": int(m.sum())})
                continue
            sub = hold[m].reset_index(drop=True)
            bias, lo, hi = cluster_bias(sub, err_siri[m])
            row = {"condition": cname, "bin": label, "rows": int(m.sum()), "trips": int(sub.groupby(metrics.TRIP_KEY).ngroups),
                   "mae_entur": float(np.abs(actual[m] - preds["entur"][m]).mean()),
                   "mae_siri": float(np.abs(err_siri[m]).mean()), "bias_siri": bias, "bias_lo": lo, "bias_hi": hi}
            for source, cfg in SOURCES.items():
                d = metrics.paired_bootstrap(sub, preds[cfg][m], preds["siri"][m], n_boot=2000)
                row[f"{source}_vs_siri"], row[f"{source}_lo"], row[f"{source}_hi"] = d["mae_diff"], d["ci_low"], d["ci_high"]
            rows.append(row)
            print(f"{cname:16s} {label:24s} n={m.sum():8d} bias {bias:+6.1f} [{lo:+.1f},{hi:+.1f}]  "
                  + "  ".join(f"{s} {row[f'{s}_vs_siri']:+.2f}" for s in SOURCES), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "niche_bins.csv", index=False)
    (out / "cell_correlation.json").write_text(json.dumps(
        {"train_days": train_days, "holdout_days": hold_days, "cells": cells}, indent=2))
    print(json.dumps(cells, indent=1))


if __name__ == "__main__":
    main()
