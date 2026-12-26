"""
Does weather help the delay model where the weather matters (precipitation at or below 0.5 C)? Hypothesis H6, second part.
Two time splits, both with snowy days before and inside the test days; three models with the same rows and settings:
  base = siri + calendar + network;  +weather = base + all weather inputs;  +snow = base + three inputs only
  (precipitation in frost, precipitation in warm air, air temperature; unusable readings set to missing)
MAE on the test days for snow rows, rain rows and all rows; interval: paired bootstrap of trips (optimistic, the days are few); the number of days with a gain is shown too.

  PYTHONPATH=. .venv/bin/python -W ignore -m prediction.snow_model --out prediction/results/final_2026-12-10/hypothesis_links
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prediction import metrics, train

FOLDS = [("2026-11-27", "2026-12-01"), ("2026-12-06", "2026-12-10"), ("2026-12-11", "2026-12-12"),
         ("2026-12-13", "2026-12-25")]  # the last two: only the days after the finding (the last: after the 12.12 freeze)
MODELS = {"base": ["siri", "calendar", "network"], "+weather": ["siri", "calendar", "network", "weather"], "+snow": ["siri", "calendar", "network", "snow"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    train.GROUPS["snow"] = ["snow", "rain", "t_ok"]
    days = sorted(f.stem.removeprefix("features_") for f in Path("prediction/data").glob("features_*.parquet"))
    params = train.PARAMS | dict(learning_rate=0.08, n_estimators=800)
    rows = []
    for a, b in FOLDS:
        trd, ted = [d for d in days if d < a], [d for d in days if a <= d <= b]
        df = train.load("prediction/data", [(trd, 2_500_000), (ted, 2_500_000), ([d for d in days if d > b], 1)])
        df = df[df.exp_delay.notna() & (df["mode"] == "bus") & (df.target.abs() < 3600) & (df.local_date <= b)].reset_index(drop=True)
        ok = (df.wx_dist_km <= 15) & (df.wx_age_s <= 7200) & (df.wx_precip <= 30) & (df.wx_air_temp > -35)
        ok &= ~df.wx_site.isin(["629028", "1529017", "1629006", "1829028"])
        df["t_ok"] = df.wx_air_temp.where(ok)
        df["snow"] = df.wx_precip.where(df.wx_air_temp <= .5, 0).where(ok)
        df["rain"] = df.wx_precip.where(df.wx_air_temp > .5, 0).where(ok)
        test = df[df.local_date.isin(ted)].reset_index(drop=True)
        tr = df[df.local_date.isin(trd[:-2])].reset_index(drop=True)
        va = df[df.local_date.isin(trd[-2:])].reset_index(drop=True)
        tr = tr[tr.aimed < tr.aimed.max() - 3 * 3600]
        print(f"test {a}..{b}: train {len(tr)} ({int((tr.snow >= .1).sum())} snow rows), val {len(va)}, test {len(test)} ({int((test.snow >= .1).sum())} snow rows)", flush=True)
        P = {"entur": test.exp_delay.values.astype(float)}
        for nm, gr in MODELS.items():
            m, P[nm], _ = train.fit_predict(tr, va, test, gr, params)
            print("  ", nm, "iterations", m.best_iteration_, flush=True)
        E = {k: np.abs(v - test.target.values) for k, v in P.items()}
        for lbl, mk in {"all": np.ones(len(test), bool), "snow (<=0.5 C, >=0.1)": (test.snow >= .1).values, "snow >=1": (test.snow >= 1).values,
                        "rain (>0.5 C, >=0.1)": (test.rain >= .1).values, "dry": ((test.snow == 0) & (test.rain == 0)).values}.items():
            if mk.sum() < 500:
                continue
            sub = test[mk].reset_index(drop=True)
            r = dict(test=f"{a}..{b}", rows_=lbl, n=int(mk.sum()), days=sub.local_date.nunique(), **{f"mae_{k}": e[mk].mean() for k, e in E.items()})
            for x, y in (("base", "entur"), ("+weather", "base"), ("+snow", "base")):
                d = metrics.paired_bootstrap(sub, P[x][mk], P[y][mk], n_boot=500)
                r[f"{x}-{y}"], r[f"{x}-{y} lo"], r[f"{x}-{y} hi"] = d["mae_diff"], d["ci_low"], d["ci_high"]
            dd = pd.Series(E["+snow"][mk] - E["base"][mk]).groupby(sub.local_date).mean()
            r["+snow days better"] = f"{int((dd < 0).sum())}/{len(dd)}"
            rows.append(r)
            print("  ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        pd.DataFrame(rows).to_csv(out / "snow_model.csv", index=False)


if __name__ == "__main__":
    main()
