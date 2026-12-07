"""
Entur alerts: do rows with a delay of exactly 0 matter, and where is the gain?

disruption_features.py scored the alert model on (a) all rows and (b) rows that carry a flag. Two questions it left open:

  1. Rows with target == 0 (the vehicle is exactly on time, or the feed rounds to 0) are a large share of the rows and
     cannot gain anything from an alert. What do the results look like without them? Dropping rows by the outcome
     is only a way of looking: it tells where the gain would sit, it is NOT a result a live system could get (the
     system does not know the delay is not 0). Training stays on all rows.
  2. Rows with a flag of 0 (no alert) are a different thing from rows with delay 0: they are the other 99.8%.

Output: for each subset (all / without delay 0 / without |delay| <= 60 s / flagged / flagged without delay 0) the MAE of the
SIRI + clock model A, the MAE of A + alerts (B), and the paired bootstrap difference.

  PYTHONPATH=. .venv/bin/python -m prediction.alert_variants --data prediction/data --holdout-from 2026-11-28
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prediction import metrics, train
from prediction.disruption_features import GROUPS, alert_features, alerts_table
from prediction.split import split_by_time
from prediction.traffic_placebo import add_clock


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/alert_variants")
    ap.add_argument("--holdout-from", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    hold_days = [d for d in days if d >= args.holdout_from] if args.holdout_from else days[-5:]
    train_days = [d for d in days if d not in hold_days]
    alerts = alerts_table(days, Path(args.data) / "alerts.parquet")
    df = train.load(args.data, [(train_days, 4_000_000), (hold_days, 5_000_000)])
    df = add_clock(df[df["exp_delay"].notna()].reset_index(drop=True))
    df = df.join(alert_features(df, alerts))
    train.GROUPS["clock"] = ["minute_of_day"]
    train.GROUPS["alerts"] = GROUPS["alerts"]
    hold = df[df["local_date"].isin(hold_days)].reset_index(drop=True)
    rest = df[~df["local_date"].isin(hold_days)].reset_index(drop=True)
    print(f"holdout rows {len(hold)}: delay exactly 0 in {float((hold['target'] == 0).mean()):.1%}, "
          f"|delay| <= 60 s in {float((hold['target'].abs() <= 60).mean()):.1%}; "
          f"alert flags {{ {', '.join(f'{c}: {float((hold[c] > 0).mean()):.2%}' for c in GROUPS['alerts'])} }}", flush=True)
    embargo = int(min(3 * 3600, 0.05 * (rest["aimed"].max() - rest["aimed"].min())))
    tr, va, _, _ = split_by_time(rest, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
    base = ["siri", "calendar", "network", "clock"]
    _, pa, _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, base)
    _, pb, _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, base + ["alerts"])

    nonzero = (hold["target"] != 0).values
    far = (hold["target"].abs() > 60).values
    any_flag = (hold[GROUPS["alerts"]] > 0).any(axis=1).values
    subsets = {"all rows": np.ones(len(hold), bool), "delay != 0": nonzero, "|delay| > 60 s": far}
    for c in GROUPS["alerts"]:
        f = (hold[c] > 0).values
        subsets[f"{c} = 1"] = f
        subsets[f"{c} = 1, delay != 0"] = f & nonzero
    subsets["any alert flag = 1"] = any_flag
    subsets["any alert flag = 1, delay != 0"] = any_flag & nonzero
    rows = []
    for label, m in subsets.items():
        if m.sum() < 500:
            rows.append({"rows": label, "n": int(m.sum())})
            continue
        sub = hold[m].reset_index(drop=True)
        r = metrics.paired_bootstrap(sub, pb[m], pa[m], n_boot=2000)
        row = {"rows": label, "n": int(m.sum()), "mae_A": float(np.abs(pa[m] - sub["target"]).mean()),
               "mae_B": float(np.abs(pb[m] - sub["target"]).mean()), "B_vs_A": r["mae_diff"], "lo": r["ci_low"], "hi": r["ci_high"]}
        rows.append(row)
        print(f"{label:34s} n={row['n']:8d} MAE A {row['mae_A']:7.2f} B {row['mae_B']:7.2f}  B-A {row['B_vs_A']:+.2f} [{row['lo']:+.2f}, {row['hi']:+.2f}]", flush=True)
    pd.DataFrame(rows).to_csv(out / "alert_variants.csv", index=False)


if __name__ == "__main__":
    main()
