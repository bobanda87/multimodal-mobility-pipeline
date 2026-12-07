"""
Compare the confidence intervals of two runs of the same analysis (here: before and after the number of bootstrap
resamples was raised to 5,000). For every result file present in both directories:

  point estimate  must be identical (the resampling does not touch it)
  bounds          largest and mean shift of the lower and of the upper bound
  width           mean change of the width of the interval, in percent
  significance    rows where "the interval contains 0" differs between the runs (these are the ones that matter)

  PYTHONPATH=. .venv/bin/python -m prediction.compare_intervals --old <dir of the old run> --new <dir of the new run> [--out file.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EST = ["r", "effect"]
NON_KEYS = {"n", "r", "effect", "lo", "hi", "bins", "half_hours", "reference_mean", "hubs", "days", "trips", "rows"}


def compare_file(old: pd.DataFrame, new: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    est = next((c for c in EST if c in new.columns), None)
    if est is None or "lo" not in new.columns:
        return {}, pd.DataFrame()
    keys = [c for c in new.columns if c not in NON_KEYS and c in old.columns]
    m = old.merge(new, on=keys, suffixes=("_old", "_new")).dropna(subset=[f"{est}_new", "lo_new", "hi_new", "lo_old", "hi_old"])
    if m.empty:
        return {}, pd.DataFrame()
    w_old, w_new = m["hi_old"] - m["lo_old"], m["hi_new"] - m["lo_new"]
    zero_old = (m["lo_old"] <= 0) & (m["hi_old"] >= 0)
    zero_new = (m["lo_new"] <= 0) & (m["hi_new"] >= 0)
    flips = m[zero_old != zero_new]
    stats = {"rows": len(m), "estimate_identical": bool(np.allclose(m[f"{est}_old"], m[f"{est}_new"], atol=1e-9)),
             "max_shift_lower": float((m["lo_new"] - m["lo_old"]).abs().max()), "mean_shift_lower": float((m["lo_new"] - m["lo_old"]).abs().mean()),
             "max_shift_upper": float((m["hi_new"] - m["hi_old"]).abs().max()), "mean_shift_upper": float((m["hi_new"] - m["hi_old"]).abs().mean()),
             "mean_width_change_pct": float(((w_new - w_old) / w_old.where(w_old > 0)).mean() * 100),
             "significance_flips": int(len(flips)), "significant_old": int((~zero_old).sum()), "significant_new": int((~zero_new).sum())}
    label = flips[keys].astype(str).agg(" | ".join, axis=1) if len(flips) else pd.Series(dtype=str)
    compact = pd.DataFrame({"row": label, "estimate": flips[f"{est}_new"], "lo_old": flips["lo_old"], "hi_old": flips["hi_old"],
                            "lo_new": flips["lo_new"], "hi_new": flips["hi_new"]})
    return stats, compact


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True, nargs="+")
    ap.add_argument("--new", required=True, nargs="+")
    ap.add_argument("--out", default="prediction/results/bootstrap_check/interval_comparison.csv")
    args = ap.parse_args()
    rows, flips = [], []
    for o, n in zip(args.old, args.new):
        for f in sorted(Path(n).glob("*.csv")):
            if not (Path(o) / f.name).exists():
                continue
            stats, fl = compare_file(pd.read_csv(Path(o) / f.name), pd.read_csv(f))
            if stats:
                rows.append({"analysis": Path(n).name, "file": f.name, **stats})
                if len(fl):
                    flips.append(fl.assign(analysis=Path(n).name, file=f.name))
    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(res.round(4).to_string(index=False))
    if flips:
        pd.concat(flips).to_csv(Path(args.out).with_name("significance_flips.csv"), index=False)
        print("\nROWS WHERE THE CONCLUSION 'INTERVAL CONTAINS 0' CHANGED")
        print(pd.concat(flips).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
