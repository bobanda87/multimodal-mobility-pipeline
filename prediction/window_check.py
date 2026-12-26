"""
Why does the model in use (trained 2026-11-20 on 4 days, 15.-18.11) beat every nightly challenger trained on up to 32
days? Same holdout, same pipeline as the nightly job (prediction.nightly.run), only the training window changes.

Variants (training days; holdout 23.-25.12 for all, the same rows):
  nov4     15.-18.11       the champion's days, retrained with today's code and features
  recent4  19.-22.12       four days, just before the holdout
  recent14 09.-22.12
  win32    21.11.-22.12    the nightly window of 2026-12-26
plus the champion itself (read from S3) and Entur's estimate. Each training group is capped at MAX_TRAIN_ROWS and the
holdout at MAX_HOLD_ROWS (as in the nightly job), with the loader that thins by journey and operating day.

Reads the local feature tables (prediction/data/features_<day>.parquet, built with today's code), so a difference
against the nightly reports (features built in S3 night by night) points at the features, not the window.

    PYTHONPATH=. .venv/bin/python -m prediction.window_check [--out prediction/results/window_check_2026-12-26]
"""
import argparse
import json
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from prediction import metrics, nightly, train
from prediction.split import split_by_time

DATA = Path("prediction/data")
HOLDOUT = ("2026-12-23", "2026-12-25")
VARIANTS = {"nov4": ("2026-11-15", "2026-11-18"), "recent4": ("2026-12-19", "2026-12-22"),
            "recent14": ("2026-12-09", "2026-12-22"), "win32": ("2026-11-21", "2026-12-22")}


def days(a: str, b: str) -> list[str]:
    d0, d1 = date.fromisoformat(a), date.fromisoformat(b)
    return [f"{d0 + timedelta(days=i)}" for i in range((d1 - d0).days + 1)]


def load(train_days: list[str], hold_days: list[str]) -> pd.DataFrame:
    """The nightly job's loading on a folder that holds only these days (the loader reads every file of its folder)."""
    with tempfile.TemporaryDirectory() as tmp:
        for d in train_days + hold_days:
            os.symlink((DATA / f"features_{d}.parquet").resolve(), Path(tmp) / f"features_{d}.parquet")
        df = train.load(tmp, [(train_days, nightly.MAX_TRAIN_ROWS), (hold_days, nightly.MAX_HOLD_ROWS)])
    df = df[df["exp_delay"].notna()].reset_index(drop=True)
    df["bk_bikes_delta"] = df["bk_bikes"] - df["bk_bikes_prev"]
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="prediction/results/window_check_2026-12-26")
    ap.add_argument("--only", nargs="*", help="run only these variants")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    hold_days = days(*HOLDOUT)
    meta, booster = nightly.champion()
    results = {"holdout_days": hold_days, "champion": {k: meta.get(k) for k in ("model_key", "train_days")}, "variants": {}}
    for name, (a, b) in VARIANTS.items():
        if args.only and name not in args.only:
            continue
        train_days = days(a, b)
        df = load(train_days, hold_days)
        hold = df[df["local_date"].isin(hold_days)].reset_index(drop=True)
        rest = df[~df["local_date"].isin(hold_days)].reset_index(drop=True)
        del df
        embargo = int(min(3 * 3600, 0.05 * (rest["aimed"].max() - rest["aimed"].min())))
        tr, va, _, _ = split_by_time(rest, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
        model, pred, _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, train.CONFIGS[nightly.CONFIG])
        preds = {"entur": hold["exp_delay"].values.astype(float), "champion": nightly.predict_champion(booster, hold),
                 name: pred}
        mae = metrics.table(hold, preds).set_index("model")["mae"].round(2).to_dict()
        boot = metrics.paired_bootstrap(hold, pred, preds["champion"])
        r = {"train_days": [train_days[0], train_days[-1], len(train_days)], "train_rows": len(rest),
             "holdout_rows": len(hold), "best_iteration": int(model.best_iteration_ or 0), "mae": mae,
             "vs_champion": {k: round(v, 2) for k, v in boot.items()}}
        results["variants"][name] = r
        print(name, json.dumps(r), flush=True)
        (out / "window_check.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
