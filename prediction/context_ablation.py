"""
How much does each kind of context add to the prediction of public transport delay? (hypothesis H6)

Stepwise, each step adds one group of inputs to the previous model (LightGBM on the earlier days, tested on the later days,
same split as the other analyses):

  0 SIRI only            the real-time delay of the vehicle and Entur's own estimate
  1 + regime             hour of the day and weekday
  2 + network            mode, operator, line, stop position
  3 + weather            air and road temperature, precipitation, wind, humidity
  4 + road traffic       travel time ratio of the site next to the stop
  5 + bikes              bikes available and their change at the nearest stations

Output: MAE of every step and the paired trip-level bootstrap difference of every step to the previous one and of the
last step to Entur; the same by regime (weekday rush hours, weekday other hours, weekend; rain or dry) for the weather
and traffic steps; and the importance of each group of inputs in the last model (share of the mean absolute SHAP value).

  PYTHONPATH=. .venv/bin/python -m prediction.context_ablation --data prediction/data --holdout-from 2026-11-28
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from prediction import metrics, train
from prediction.split import split_by_time

STEPS = {
    "0 siri": ["siri"],
    "1 +regime": ["siri", "calendar"],
    "2 +network": ["siri", "calendar", "network"],
    "3 +weather": ["siri", "calendar", "network", "weather"],
    "4 +traffic": ["siri", "calendar", "network", "weather", "traffic"],
    "5 +bikes": ["siri", "calendar", "network", "weather", "traffic", "bikes"],
}


def regimes(h: pd.DataFrame) -> dict[str, np.ndarray]:
    weekday = h["dow"] <= 5
    rush = weekday & (h["hour"].between(7, 9) | h["hour"].between(15, 17))
    wx_ok = (h["wx_dist_km"] <= 15) & (h["wx_age_s"] <= 7200) & (h["wx_precip"] <= 50)
    rain = wx_ok & (h["wx_precip"] >= 0.1)
    dry = wx_ok & (h["wx_precip"] < 0.1)
    return {"all rows": np.ones(len(h), bool), "weekday rush hours": rush.values, "weekday other hours": (weekday & ~rush).values,
            "weekend": (~weekday).values, "rain (>= 0.1 mm/h)": rain.values, "dry": dry.values,
            "rain, weekday rush hours": (rain & rush).values}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/context_ablation")
    ap.add_argument("--holdout-from", default=None)
    ap.add_argument("--holdout-to", default=None, help="last test day; later days are not used at all")
    ap.add_argument("--max-train-rows", type=int, default=4_000_000)
    ap.add_argument("--max-hold-rows", type=int, default=5_000_000,
                    help="3000000 with --holdout-from 2026-12-09 --holdout-to 2026-12-11 gives the rows of prediction.ablation")
    ap.add_argument("--shap-rows", type=int, default=100_000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    if args.holdout_to:
        days = [d for d in days if d <= args.holdout_to]
    hold_days = [d for d in days if d >= args.holdout_from] if args.holdout_from else days[-5:]
    train_days = [d for d in days if d not in hold_days]
    df = train.load(args.data, [(train_days, args.max_train_rows), (hold_days, args.max_hold_rows)])
    df = df[df["exp_delay"].notna() & df["local_date"].isin(days)].reset_index(drop=True)  # train.load reads every file
    df["bk_bikes_delta"] = df["bk_bikes"] - df["bk_bikes_prev"]
    hold = df[df["local_date"].isin(hold_days)].reset_index(drop=True)
    rest = df[~df["local_date"].isin(hold_days)].reset_index(drop=True)
    embargo = int(min(3 * 3600, 0.05 * (rest["aimed"].max() - rest["aimed"].min())))
    tr, va, _, _ = split_by_time(rest, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
    print(f"train {len(tr)}, holdout {len(hold)}, holdout days {hold_days}", flush=True)

    preds, models = {"entur": hold["exp_delay"].values.astype(float)}, {}
    for name, groups in STEPS.items():
        m, p, meta = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, groups)
        preds[name], models[name] = p, (m, meta)
        print(f"{name}: MAE {np.abs(p - hold['target'].values).mean():.2f} (iterations {m.best_iteration_})", flush=True)

    names = list(STEPS)
    rows = []
    for label, mask in regimes(hold).items():
        if mask.sum() < 1000:  # e.g. no weekend among the test days
            print(f"\n{label}: {int(mask.sum())} rows, skipped", flush=True)
            continue
        sub = hold[mask].reset_index(drop=True)
        row = {"regime": label, "n": int(mask.sum()), "mae_entur": float(np.abs(preds["entur"][mask] - sub["target"]).mean())}
        for n in names:
            row[f"mae_{n}"] = float(np.abs(preds[n][mask] - sub["target"]).mean())
        for prev, cur in zip(["entur"] + names[:-1], names):
            d = metrics.paired_bootstrap(sub, preds[cur][mask], preds[prev][mask], n_boot=2000)
            row[f"{cur}_vs_prev"], row[f"{cur}_lo"], row[f"{cur}_hi"] = d["mae_diff"], d["ci_low"], d["ci_high"]
        rows.append(row)
        print(f"\n{label} (n={row['n']}, Entur MAE {row['mae_entur']:.1f})", flush=True)
        for prev, cur in zip(["entur"] + names[:-1], names):
            print(f"   {cur:12s} MAE {row[f'mae_{cur}']:7.2f}  vs {prev:10s} {row[f'{cur}_vs_prev']:+.2f} [{row[f'{cur}_lo']:+.2f}, {row[f'{cur}_hi']:+.2f}]", flush=True)
    pd.DataFrame(rows).to_csv(out / "steps_by_regime.csv", index=False)

    # every step against Entur by mode, with the trip bootstrap (step 2 has the inputs of the nightly model)
    rows = []
    print("\nBY MODE: each step against Entur", flush=True)
    for mode in sorted(hold["mode"].dropna().unique()):
        mask = (hold["mode"] == mode).values
        sub = hold[mask].reset_index(drop=True)
        row = {"mode": mode, "n": int(mask.sum()), "trips": int(sub.groupby(metrics.TRIP_KEY).ngroups),
               "mae_entur": float(np.abs(preds["entur"][mask] - sub["target"]).mean())}
        for n in names:
            d = metrics.paired_bootstrap(sub, preds[n][mask], preds["entur"][mask], n_boot=2000)
            row[f"mae_{n}"] = float(np.abs(preds[n][mask] - sub["target"]).mean())
            row[f"{n}_vs_entur"], row[f"{n}_lo"], row[f"{n}_hi"] = d["mae_diff"], d["ci_low"], d["ci_high"]
        rows.append(row)
        print(f"   {mode:6s} n={row['n']:8d} Entur {row['mae_entur']:7.2f}  " + "  ".join(
            f"{n.split()[1]} {row[f'mae_{n}']:.2f} ({row[f'{n}_vs_entur']:+.2f} [{row[f'{n}_lo']:+.2f}, {row[f'{n}_hi']:+.2f}])"
            for n in (names[0], names[2])), flush=True)
    pd.DataFrame(rows).to_csv(out / "steps_by_mode.csv", index=False)

    m, (cols, cats) = models[names[-1]]
    samp = hold.sample(min(args.shap_rows, len(hold)), random_state=0)
    contrib = m.booster_.predict(train.to_matrix(samp, cols, cats), pred_contrib=True)[:, :-1]
    mean_abs = pd.Series(np.abs(contrib).mean(axis=0), index=cols)
    group_of = {c: g for g, cs in train.GROUPS.items() for c in cs}
    by_group = mean_abs.groupby(group_of).sum().sort_values(ascending=False)
    imp = pd.DataFrame({"group": by_group.index, "mean_abs_shap_s": by_group.values, "share": by_group.values / by_group.sum()})
    imp.to_csv(out / "importance_by_group.csv", index=False)
    mean_abs.sort_values(ascending=False).rename("mean_abs_shap_s").to_csv(out / "importance_by_feature.csv")
    print("\nIMPORTANCE of the groups in the last model (mean |SHAP|, seconds of correction to Entur's estimate)")
    print(imp.round(3).to_string(index=False))
    print(mean_abs.sort_values(ascending=False).head(15).round(2).to_string())
    (out / "summary.json").write_text(json.dumps({"train_days": train_days, "holdout_days": hold_days}, indent=2))


if __name__ == "__main__":
    main()
