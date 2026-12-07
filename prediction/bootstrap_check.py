"""
Is the day the right unit for the bootstrap? Intervals of the correlations between modes with three ways of resampling.

corr_ci (prediction/multimodal_links.py) resamples whole days independently. That treats the days as exchangeable. If the
days depend on each other (weather lasting several days, a disruption over a weekend, weekday against weekend) the interval
is too narrow. Same correlations (raw, 15-minute Oslo panel of mode_regimes.py), three ways of drawing the days:

  days             whole days, with replacement (what the analyses use)
  weekday/weekend  the same, but inside the group of weekdays and the group of weekend days (the mix stays as observed)
  blocks of 3 / 7  circular moving blocks of 3 or 7 consecutive days (keeps the dependence between neighbouring days)

and the lag-1 autocorrelation of the daily mean delay of each mode. 5,000 resamples, percentile interval, seed 0.

  PYTHONPATH=. .venv/bin/python -m prediction.bootstrap_check --data prediction/data --out prediction/results/bootstrap_check
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from prediction.mode_regimes import MODES, panel

N_BOOT = 5000


def day_stats(x: np.ndarray, y: np.ndarray, day: np.ndarray) -> tuple[list[str], np.ndarray]:
    ok = ~(np.isnan(x) | np.isnan(y))
    df = pd.DataFrame({"d": day[ok], "n": 1.0, "x": x[ok], "y": y[ok], "xx": x[ok] ** 2, "yy": y[ok] ** 2, "xy": x[ok] * y[ok]})
    g = df.groupby("d").sum().sort_index()
    return list(g.index), g[["n", "x", "y", "xx", "yy", "xy"]].values


def r_of(s: np.ndarray) -> float:
    n, sx, sy, sxx, syy, sxy = s
    den = np.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))
    return (n * sxy - sx * sy) / den if den > 0 else np.nan


def intervals(days: list[str], m: np.ndarray, rng: np.random.Generator) -> dict[str, tuple[float, float]]:
    k = len(days)
    weekend = np.array([pd.Timestamp(d).dayofweek >= 5 for d in days])
    out = {}

    def run(draw):
        b = [r_of(m[draw()].sum(axis=0)) for _ in range(N_BOOT)]
        return float(np.nanquantile(b, 0.025)), float(np.nanquantile(b, 0.975))
    out["days"] = run(lambda: rng.integers(0, k, k))
    wk, we = np.where(~weekend)[0], np.where(weekend)[0]
    out["weekday/weekend"] = run(lambda: np.concatenate([rng.choice(wk, len(wk)), rng.choice(we, len(we))]))
    for L in (3, 7):
        nb = int(np.ceil(k / L))
        out[f"blocks of {L}"] = run(lambda: ((rng.integers(0, k, nb)[:, None] + np.arange(L)) % k).ravel()[:k])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/bootstrap_check")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    g = panel(args.data, days)
    modes = [m for m in MODES if m in g]
    rng = np.random.default_rng(0)
    rows = []
    for a, b in combinations(modes, 2):
        d, m = day_stats(g[a].values, g[b].values, g["day"].values)
        row = {"pair": f"{a} - {b}", "days": len(d), "r": r_of(m.sum(axis=0))}
        for name, (lo, hi) in intervals(d, m, rng).items():
            row[f"{name} lo"], row[f"{name} hi"], row[f"{name} width"] = lo, hi, hi - lo
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "intervals.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["pair", "days", "r"] + [f"{k} {s}" for k in ["days", "weekday/weekend", "blocks of 3", "blocks of 7"] for s in ["lo", "hi"]]
    print("RAW CORRELATION, 95% interval by resampling scheme")
    print(res[cols].round(2).to_string(index=False))
    print("\nWIDTH of the interval relative to resampling single days")
    w = res[["pair"] + [c for c in res.columns if c.endswith("width")]].copy()
    for c in [c for c in w.columns if c.endswith("width")]:
        w[c] = w[c] / res["days width"]
    print(w.round(2).to_string(index=False))

    daily = g.assign(d=g["day"]).groupby("d")[modes].mean().sort_index()
    ac = pd.DataFrame({"mode": modes, "days": [int(daily[m].notna().sum()) for m in modes],
                       "lag-1 autocorrelation of the daily mean delay": [float(daily[m].autocorr(1)) for m in modes],
                       "lag-7": [float(daily[m].autocorr(7)) for m in modes]})
    ac.to_csv(out / "daily_autocorrelation.csv", index=False)
    print("\nDEPENDENCE BETWEEN NEIGHBOURING DAYS (daily mean delay)")
    print(ac.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
