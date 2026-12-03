"""
Will the vehicle be late by more than N minutes? (decision support, hypothesis H5)

A manager or a passenger rarely needs the delay in seconds; they need a warning: "this departure will be more than
3 (5) minutes late". Here the same data is turned into that decision, 5 and 15 minutes before the prediction time (horizon_s):

  Entur rule        warn when Entur's own estimate says the delay is above the threshold
  Persistence rule  warn when the last observed delay of the vehicle is above the threshold
  Model             LightGBM classifier on SIRI + regime + network (+ weather + traffic as a second variant)

Per threshold and horizon: PR-AUC, ROC-AUC, the best F1 (threshold of the score chosen on validation days), precision and recall
there, the number of warnings per 1000 predictions, and recall at precision 0.8. Interval of the PR-AUC by bootstrapping trips.

  PYTHONPATH=. .venv/bin/python -m prediction.delay_classification --data prediction/data --holdout-from 2026-11-28
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from prediction import metrics, train
from prediction.split import split_by_time

THRESHOLDS_S = (180, 300)
VARIANTS = {"model (siri+regime+network)": ["siri", "calendar", "network"],
            "model (+weather+traffic)": ["siri", "calendar", "network", "weather", "traffic"]}


def best_f1(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f[:-1]))
    return float(t[i])


def evaluate(y, s, thr=None, n_trips_boot=0, trips=None):
    if thr is None:
        thr = best_f1(y, s)
    w = s >= thr
    tp = float((w & y).sum())
    prec, rec = tp / max(w.sum(), 1), tp / max(y.sum(), 1)
    p, r, _ = precision_recall_curve(y, s)
    rec80 = float(r[p >= 0.8].max()) if (p >= 0.8).any() else 0.0
    return {"pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-12), "warnings_per_1000": float(1000 * w.mean()), "recall_at_precision_0.8": rec80}


def pr_auc_ci(y, s, codes, n_boot=100, seed=0):
    rng = np.random.default_rng(seed)
    n = codes.max() + 1
    order = np.argsort(codes, kind="stable")
    y, s, codes = y[order], s[order], codes[order]
    starts = np.searchsorted(codes, np.arange(n + 1))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([np.arange(starts[k], starts[k + 1]) for k in pick])
        vals.append(average_precision_score(y[idx], s[idx]))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/delay_classification")
    ap.add_argument("--holdout-from", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    hold_days = [d for d in days if d >= args.holdout_from] if args.holdout_from else days[-5:]
    train_days = [d for d in days if d not in hold_days]
    df = train.load(args.data, [(train_days, 3_000_000), (hold_days, 2_000_000)])
    df = df[df["exp_delay"].notna()].reset_index(drop=True)
    df["bk_bikes_delta"] = df["bk_bikes"] - df["bk_bikes_prev"]
    hold_all = df[df["local_date"].isin(hold_days)].reset_index(drop=True)
    rest_all = df[~df["local_date"].isin(hold_days)].reset_index(drop=True)
    embargo = int(min(3 * 3600, 0.05 * (rest_all["aimed"].max() - rest_all["aimed"].min())))
    tr, va, _, _ = split_by_time(rest_all, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
    rows = []
    for horizon in (300, 900):
        hold = hold_all[hold_all["horizon_s"] == horizon].reset_index(drop=True)
        trn, val = rest_all.iloc[tr], rest_all.iloc[va]
        trn, val = trn[trn["horizon_s"] == horizon], val[val["horizon_s"] == horizon]
        codes = pd.factorize(pd.MultiIndex.from_frame(hold[metrics.TRIP_KEY]))[0]
        print(f"\nhorizon {horizon} s: train {len(trn)}, val {len(val)}, holdout {len(hold)}", flush=True)
        for thr_s in THRESHOLDS_S:
            y_h, y_t, y_v = (hold["target"] > thr_s).values, (trn["target"] > thr_s).values, (val["target"] > thr_s).values
            scores = {"Entur rule": hold["exp_delay"].values.astype(float),
                      "Persistence rule": np.where(hold["last_delay"].notna(), hold["last_delay"], hold["exp_delay"]).astype(float)}
            val_scores = {"Entur rule": val["exp_delay"].values.astype(float),
                          "Persistence rule": np.where(val["last_delay"].notna(), val["last_delay"], val["exp_delay"]).astype(float)}
            for name, groups in VARIANTS.items():
                cols = train.feature_columns([g for g in groups if g != "horizon"])
                cols = [c for c in cols if c != "horizon_s"]
                cats = {c: pd.Index(trn[c].dropna().unique()) for c in train.CATEGORICAL if c in cols}
                clf = lgb.LGBMClassifier(objective="binary", learning_rate=0.05, n_estimators=1500, num_leaves=63, min_child_samples=100,
                                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=6, random_state=0)
                clf.fit(train.to_matrix(trn, cols, cats), y_t, eval_set=[(train.to_matrix(val, cols, cats), y_v)],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
                scores[name] = clf.predict_proba(train.to_matrix(hold, cols, cats))[:, 1]
                val_scores[name] = clf.predict_proba(train.to_matrix(val, cols, cats))[:, 1]
            for name, s in scores.items():
                thr = best_f1(y_v, val_scores[name])
                res = evaluate(y_h, s, thr)
                res["pr_auc_lo"], res["pr_auc_hi"] = pr_auc_ci(y_h, s, codes)
                rows.append({"horizon_s": horizon, "late_over_s": thr_s, "method": name, "positive_share": float(y_h.mean()), **res})
                print(f"  >{thr_s:3d}s  {name:30s} PR-AUC {res['pr_auc']:.3f} [{res['pr_auc_lo']:.3f},{res['pr_auc_hi']:.3f}] "
                      f"ROC {res['roc_auc']:.3f} P {res['precision']:.2f} R {res['recall']:.2f} F1 {res['f1']:.2f} "
                      f"warn/1000 {res['warnings_per_1000']:.0f} R@P0.8 {res['recall_at_precision_0.8']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "classification.csv", index=False)


if __name__ == "__main__":
    main()
