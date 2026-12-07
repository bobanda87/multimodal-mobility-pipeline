"""
Ablation on the nightly split: which data sources earn their place?

Takes the feature tables of the complete days that the nightly job has built (S3 prediction/features/), keeps the last
days as a holdout exactly as the nightly job does, trains every configuration of train.CONFIGS on the rest and writes
overall / per-horizon / per-mode errors plus paired trip-level bootstrap differences:

  every configuration against Entur,   and   every added source against the SIRI-only model.

  PYTHONPATH=. .venv/bin/python -m prediction.ablation --out prediction/results/ablation

The data is thinned by whole trips the same way as in the nightly job, so the run fits in 16 GB.
"""
import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from prediction import metrics, nightly, train
from prediction.split import split_by_time

AGAINST_SIRI = ["siri+weather", "siri+bikes", "siri+traffic", "siri+weather+bikes", "siri+all"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="prediction/results/ablation")
    ap.add_argument("--holdout-days", type=int, default=None, help="default: as the nightly job (a third, at most 3)")
    ap.add_argument("--last-day", default=None, help="ignore feature days after this local day, YYYY-MM-DD (freezes the data set)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="ablation_"))
    try:
        days = nightly.download_window(work, datetime.now(timezone.utc))
        if args.last_day:
            days = [d for d in days if d <= args.last_day]
        n_hold = args.holdout_days or min(nightly.HOLDOUT_DAYS, max(1, len(days) // 3))
        holdout_days, train_days = days[-n_hold:], days[:-n_hold]
        print(f"train days {train_days}, holdout days {holdout_days}", flush=True)
        df = train.load(str(work), [(train_days, nightly.MAX_TRAIN_ROWS), (holdout_days, nightly.MAX_HOLD_ROWS)])
        df = df[df["exp_delay"].notna()].reset_index(drop=True)
        df["bk_bikes_delta"] = df["bk_bikes"] - df["bk_bikes_prev"]
        hold = df[df["local_date"].isin(holdout_days)].reset_index(drop=True)
        rest = df[~df["local_date"].isin(holdout_days)].reset_index(drop=True)
        embargo = int(min(3 * 3600, 0.05 * (rest["aimed"].max() - rest["aimed"].min())))
        tr, va, _, _ = split_by_time(rest, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
        print(f"rows: train {len(tr)}, val {len(va)}, holdout {len(hold)}; "
              f"holdout trips {hold.groupby(metrics.TRIP_KEY).ngroups}", flush=True)

        preds = {"entur": hold["exp_delay"].values.astype(float),
                 "persistence": np.where(hold["last_delay"].notna(), hold["last_delay"], hold["exp_delay"]).astype(float),
                 "zero": np.zeros(len(hold)),
                 "historical_mean": train.historical_mean(rest.iloc[tr], hold)}
        models, iterations = {}, {}
        for name, groups in train.CONFIGS.items():
            m, p, _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, groups)
            preds[name], models[name], iterations[name] = p, m, m.best_iteration_
            print(f"{name}: best iteration {m.best_iteration_}, MAE {np.abs(p - hold['target'].values).mean():.2f}", flush=True)

        overall = metrics.table(hold, preds)
        overall.to_csv(out / "metrics_overall.csv", index=False)
        metrics.table(hold, preds, ["horizon_s"]).to_csv(out / "metrics_by_horizon.csv", index=False)
        metrics.table(hold, preds, ["mode"]).to_csv(out / "metrics_by_mode.csv", index=False)
        boot = {f"{n}_vs_entur": metrics.paired_bootstrap(hold, preds[n], preds["entur"]) for n in train.CONFIGS}
        boot.update({f"{n}_vs_siri": metrics.paired_bootstrap(hold, preds[n], preds["siri"]) for n in AGAINST_SIRI})
        boot["siri+all_vs_siri+weather+bikes"] = metrics.paired_bootstrap(
            hold, preds["siri+all"], preds["siri+weather+bikes"])
        (out / "summary.json").write_text(json.dumps({
            "train_days": train_days, "holdout_days": holdout_days, "train_rows": len(tr), "val_rows": len(va),
            "holdout_rows": len(hold), "best_iteration": iterations, "bootstrap": boot}, indent=2))
        print(overall.to_string(index=False))
        print(json.dumps(boot, indent=1))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
