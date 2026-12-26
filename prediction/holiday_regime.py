"""
Holiday regime: do the Christmas days (and the weekdays just before them) behave like ordinary days?

The published winter paper saw, in one window only (W-A2, Christmas 2025), that rush-hour delay was lower than
off-peak delay (ratio 0.75-0.83), the opposite of an ordinary weekday. This checks the same thing in the autumn data
of the new system, together with how much service ran and how late it was.

Per local day and mode (horizon 300 s rows, |delay| < 1 h, 06-22 h, so every stop call counts once):
  trips          distinct trips with at least one stop call
  delay          mean recorded delay (s) and share of calls more than 3 min late
  rush ratio     mean delay in 07-09 and 15-17 h divided by mean delay in the other hours 06-22, the paper's measure
Both all of Norway and Oslo (the bounding box of multimodal_links).

Day types: ordinary weekday (Mon-Fri up to --break-from), Saturday, Sunday, the weekdays from --break-from up to
23.12 (school break / week before Christmas), 24.12 (Christmas Eve) and 25.12 (Christmas Day). A special day is set
against the distribution of the ordinary days of the closest kind (weekdays for the break days and 24.12, Sundays for
25.12): its value, the ordinary days' median and range, and its rank (how many ordinary days lie below it). With one or
two special days this is a description, not a test; the break weekdays (3 days) also get a day bootstrap of the
difference against ordinary weekdays (5,000 resamples).

  PYTHONPATH=. .venv/bin/python -m prediction.holiday_regime --data prediction/data --out prediction/results/final_2026-12-25/holiday_regime
"""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

BBOX = "stop_lat BETWEEN 59.80 AND 60.05 AND stop_lon BETWEEN 10.55 AND 10.95"   # Oslo, as in multimodal_links
RUSH = "(hour BETWEEN 7 AND 9 OR hour BETWEEN 15 AND 17)"
RNG = np.random.default_rng(7)


def daily(data: str, where: str) -> pd.DataFrame:
    return duckdb.sql(f"""
        SELECT local_date AS day, mode, count(DISTINCT trip_id) AS trips, count(*) AS calls,
               avg(target) AS delay, avg((target > 180)::INT) AS late3,
               avg(target) FILTER (WHERE {RUSH}) AS d_rush, avg(target) FILTER (WHERE NOT {RUSH}) AS d_other
        FROM read_parquet('{data}/features_*.parquet')
        WHERE horizon_s = 300 AND abs(target) < 3600 AND hour BETWEEN 6 AND 22 AND {where}
        GROUP BY ALL
        UNION ALL
        SELECT local_date, 'all', count(DISTINCT trip_id), count(*), avg(target), avg((target > 180)::INT),
               avg(target) FILTER (WHERE {RUSH}), avg(target) FILTER (WHERE NOT {RUSH})
        FROM read_parquet('{data}/features_*.parquet')
        WHERE horizon_s = 300 AND abs(target) < 3600 AND hour BETWEEN 6 AND 22 AND {where}
        GROUP BY ALL""").df().assign(rush_ratio=lambda d: d.d_rush / d.d_other)


def day_type(day: str, break_from: str) -> str:
    if day == "2026-12-24":
        return "christmas eve"
    if day == "2026-12-25":
        return "christmas day"
    dow = pd.Timestamp(day).dayofweek
    if dow == 5:
        return "saturday"
    if dow == 6:
        return "sunday"
    return "break weekday" if day >= break_from else "ordinary weekday"


def compare(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (area, mode), g in d.groupby(["area", "mode"]):
        ref = {"weekday": g[g.type == "ordinary weekday"], "sunday": g[g.type == "sunday"]}
        for t, against in (("break weekday", "weekday"), ("christmas eve", "weekday"), ("christmas day", "sunday"), ("saturday", "weekday"), ("sunday", "weekday")):
            s, r = g[g.type == t], ref[against]
            if s.empty or len(r) < 3:
                continue
            for m in ("trips", "delay", "late3", "rush_ratio"):
                v, rv = s[m].values, r[m].values
                row = dict(area=area, mode=mode, type=t, against=against, metric=m, n_special=len(v), n_ref=len(rv),
                           special=float(np.mean(v)), ref_median=float(np.median(rv)), ref_min=float(rv.min()), ref_max=float(rv.max()),
                           below=int((rv < np.mean(v)).sum()), diff=float(np.mean(v) - np.mean(rv)))
                if len(v) >= 3:   # day bootstrap of the difference of means
                    bs = [RNG.choice(v, len(v)).mean() - RNG.choice(rv, len(rv)).mean() for _ in range(5000)]
                    row["lo"], row["hi"] = (float(x) for x in np.quantile(bs, [.025, .975]))
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--break-from", default="2026-12-21", help="first weekday counted as the week before Christmas")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.concat([daily(a.data, "TRUE").assign(area="norway"), daily(a.data, BBOX).assign(area="oslo")])
    d["type"] = [day_type(x, a.break_from) for x in d.day]
    d = d.sort_values(["area", "mode", "day"])
    d.to_csv(out / "daily.csv", index=False)
    c = compare(d)
    c.to_csv(out / "compare.csv", index=False)
    pd.set_option("display.width", 250)
    for area in ("norway", "oslo"):
        x = d[(d.area == area) & (d["mode"] == "all")][["day", "type", "trips", "delay", "late3", "d_rush", "d_other", "rush_ratio"]]
        print(f"\n== {area}, all modes, per day\n{x.round(3).to_string(index=False)}")
    show = c[c.type.isin(["break weekday", "christmas eve", "christmas day"])]
    print("\n== special days against ordinary days\n" + show.round(3).to_string(index=False))
    (out / "summary.json").write_text(json.dumps({"days": sorted(d.day.unique().tolist()), "break_from": a.break_from}, indent=2))


if __name__ == "__main__":
    main()
