"""
Is the traffic gain real information, or only the time of day in disguise?

Road congestion rises and falls with the rush hour, and so do delays. The model already knows the hour and the weekday,
but not the minute: a travel time could earn its gain by telling the model where inside the hour it is. Two controls:

  A  SIRI-only model plus the minute of the day (a fine clock)            the baseline
  B  A plus the real traffic features of the travel time site near the stop
  C  A plus traffic features SHUFFLED among rows of the same 15 minutes   the placebo: the same time information
                                                                          about congestion, but not from the
                                                                          site near the stop

If B beats A and C does not, the gain comes from the road next to the stop, not from the clock.
Differences are MAE (seconds, negative = better), on the holdout rows that have a travel time site within 300 m,
with a paired bootstrap over trips.

  PYTHONPATH=. .venv/bin/python -m prediction.traffic_placebo --data prediction/data --holdout-from 2026-11-28
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prediction import metrics, train
from prediction.split import split_by_time

TT_COLS = ["tt_ratio", "tt_trend", "tt_seconds", "tt_dist_m"]
OSLO_OFFSET_S = 3600  # winter time; the days analysed are all after the clock change of 25 October
BASE = ["siri", "calendar", "network", "fine_time"]


def add_clock(df: pd.DataFrame) -> pd.DataFrame:
    df["minute_of_day"] = ((df["t_pred"] + OSLO_OFFSET_S) % 86400) // 60
    return df


def shuffle_within_quarters(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Permute the traffic features among the rows that have them inside each 15-minute window of the prediction time."""
    out = df.copy()
    has = out["tt_ratio"].notna()
    key = (out["t_pred"] // 900).astype("int64")
    rng = np.random.default_rng(seed)
    for _, idx in out[has].groupby(key[has]).groups.items():
        idx = np.asarray(idx)
        out.loc[idx, TT_COLS] = out.loc[rng.permutation(idx), TT_COLS].values
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/traffic_placebo")
    ap.add_argument("--holdout-from", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    hold_days = [d for d in days if d >= args.holdout_from] if args.holdout_from else days[-5:]
    train_days = [d for d in days if d not in hold_days]
    df = train.load(args.data, [(train_days, 4_000_000), (hold_days, 5_000_000)])
    df = add_clock(df[df["exp_delay"].notna()].reset_index(drop=True))
    train.GROUPS["fine_time"] = ["minute_of_day"]
    hold = df[df["local_date"].isin(hold_days)].reset_index(drop=True)
    rest = df[~df["local_date"].isin(hold_days)].reset_index(drop=True)
    embargo = int(min(3 * 3600, 0.05 * (rest["aimed"].max() - rest["aimed"].min())))
    tr, va, _, _ = split_by_time(rest, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
    print(f"train {len(tr)}, val {len(va)}, holdout {len(hold)}", flush=True)

    preds = {}
    _, preds["A clock"], _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, BASE)
    print("A done", flush=True)
    _, preds["B traffic"], _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, BASE + ["traffic"])
    print("B done", flush=True)
    rest_s, hold_s = shuffle_within_quarters(rest), shuffle_within_quarters(hold)
    _, preds["C placebo"], _ = train.fit_predict(rest_s.iloc[tr], rest_s.iloc[va], hold_s, BASE + ["traffic"])
    print("C done", flush=True)

    covered = (hold["tt_ratio"].notna() & hold["mode"].isin(["bus", "tram"])).values
    ratio = hold["tt_ratio"]
    bins = {"all holdout rows": np.ones(len(hold), bool), "rows with a travel time site (bus, tram)": covered,
            "  free (<=1.1)": covered & (ratio <= 1.1).values, "  slow (1.1-1.3)": covered & ((ratio > 1.1) & (ratio <= 1.3)).values,
            "  congested (1.3-1.6)": covered & ((ratio > 1.3) & (ratio <= 1.6)).values, "  jammed (>1.6)": covered & (ratio > 1.6).values}
    rows = []
    for label, m in bins.items():
        sub = hold[m].reset_index(drop=True)
        row = {"rows": label, "n": int(m.sum()), "mae_A": float(np.abs(preds["A clock"][m] - sub["target"]).mean())}
        for name in ["B traffic", "C placebo"]:
            d = metrics.paired_bootstrap(sub, preds[name][m], preds["A clock"][m], n_boot=2000)
            row[f"{name[0]}_vs_A"], row[f"{name[0]}_lo"], row[f"{name[0]}_hi"] = d["mae_diff"], d["ci_low"], d["ci_high"]
        rows.append(row)
        print(f"{label:42s} n={m.sum():8d} MAE A {row['mae_A']:6.2f} | B-A {row['B_vs_A']:+.2f} [{row['B_lo']:+.2f},{row['B_hi']:+.2f}]"
              f" | C-A {row['C_vs_A']:+.2f} [{row['C_lo']:+.2f},{row['C_hi']:+.2f}]", flush=True)
    pd.DataFrame(rows).to_csv(out / "traffic_placebo.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"train_days": train_days, "holdout_days": hold_days}, indent=2))


if __name__ == "__main__":
    main()
