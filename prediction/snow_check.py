"""
Is the link "precipitation in frost -> bus delay" (hypothesis_links.py) real? Checks on the same station-hours (all of Norway):
drop every single day / the five heaviest days / every operator; the weather of another day (placebo); dose; signed Entur error.
Reference: dry hours at <= 0.5 C of the same station, day type and hour (the locked design). Every check is repeated raw (same
station, any hour), rows "raw (same station): ...". Precipitation type is not measured: <= 0.5 C is a proxy for snow.

  PYTHONPATH=. .venv/bin/python -W ignore -m prediction.snow_check --out prediction/results/final_2026-12-10/hypothesis_links
"""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from prediction.hypothesis_links import TMP, WET, weights


SAME_HOUR = ["wx_site", "datasource", "we", "hour"]   # the locked design: same station, operator, day type and hour
RAW = ["wx_site", "datasource"]                        # raw: same station and operator, any hour
CONFIRM_FROM = "2026-12-11"                            # days collected after the effect was found (locked test)


def effect(g, ex, ref, y, days, ci=True, keys=SAME_HOUR):
    f = g[ex | ref]
    s = f.groupby(keys).ngroup().values
    di, e, v = f.day.map({d: i for i, d in enumerate(days)}).values, ex[ex | ref].values, f[y].values
    shp, M = (s.max() + 1, len(days)), {}
    for k in (True, False):
        for nm, val in (("n", np.ones(len(f))), ("y", v)):
            a = np.zeros(shp)
            np.add.at(a, (s[e == k], di[e == k]), val[e == k])
            M[k, nm] = a
    keep = (M[True, "n"].sum(1) > 0) & (M[False, "n"].sum(1) > 0)

    def est(w):
        nE, yE, nR, yR = (M[k][keep] @ w for k in ((True, "n"), (True, "y"), (False, "n"), (False, "y")))
        ok = (nE > 0) & (nR > 0)
        return np.where(ok, yE - nE * yR / np.where(nR > 0, nR, 1), 0).sum(0) / np.where(ok, nE, 0).sum(0)
    r = est(np.ones((len(days), 1)))[0]
    if not ci:
        return r
    b = est(weights(len(days), 2000).T)
    return r, *np.nanquantile(b, [.025, .975]), *np.nanquantile(b, [.05, .95]), int(M[True, "n"][keep].sum()), f[ex[ex | ref].values].day.nunique()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'; SET threads=4")
    g = con.execute(f"""SELECT wx_site, datasource, local_date AS day, hour, count(*) n, avg(target) delay, avg(target - exp_delay) entur_bias, avg(abs(target - exp_delay)) entur_mae,
        avg(CASE WHEN {WET} THEN wx_precip END) precip, avg(CASE WHEN {TMP} THEN wx_air_temp END) temp
        FROM read_parquet('prediction/data/features_*.parquet') WHERE horizon_s=300 AND abs(target)<3600 AND hour BETWEEN 6 AND 21 AND mode='bus'
        AND wx_site IS NOT NULL AND wx_site NOT IN ('629028','1529017','1629006','1829028') GROUP BY ALL HAVING count(*)>=15""").df()
    g = g[g.precip.notna() & g.temp.notna()].reset_index(drop=True)
    g["we"] = (pd.to_datetime(g.day).dt.dayofweek >= 5).astype(int)
    days = sorted(g.day.unique())
    cold = g.temp <= .5
    sn, dry = (g.precip >= .1) & cold, (g.precip < .05) & cold
    rows = []

    def rec(lbl, *a, keys=SAME_HOUR):
        r = effect(*a, days, keys=keys)
        rows.append(dict(check=lbl, estimate=r[0], lo=r[1], hi=r[2], lo90=r[3], hi90=r[4], cells=r[5], days=r[6]))
        print(f"{lbl:60s} {r[0]:8.2f} [{r[1]:8.2f};{r[2]:8.2f}] 90% [{r[3]:.2f};{r[4]:.2f}] cells {r[5]} days {r[6]}", flush=True)
    rec("precipitation in frost, delay", g, sn, dry, "delay")
    for lo, hi in ((.1, .5), (.5, 1), (1, 2), (2, 30)):
        rec(f"  dose {lo}-{hi} mm/h", g, cold & (g.precip >= lo) & (g.precip < hi), dry, "delay")
    for lo, hi in ((-30, -5), (-5, -2), (-2, .5), (.5, 2), (2, 12)):
        t = (g.temp > lo) & (g.temp <= hi)
        rec(f"  air temperature {lo}..{hi} C, wet vs dry", g, t & (g.precip >= .1), t & (g.precip < .05), "delay")
    for y in ("entur_bias", "entur_mae"):
        rec(f"Entur {y}", g, sn, dry, y)
    warm = g.temp > 1
    rec("rain > 1 C, delay", g, warm & (g.precip >= .1), warm & (g.precip < .05), "delay")
    cnt = g[sn].groupby("day").size().sort_values(ascending=False)
    print("cells per day:", cnt.to_dict())
    l1 = {d: effect(g[g.day != d].reset_index(drop=True), sn[g.day != d].reset_index(drop=True), dry[g.day != d].reset_index(drop=True), "delay", days, False) for d in days}
    print("leave one day out:", round(min(l1.values()), 1), round(max(l1.values()), 1), min(l1, key=l1.get))
    for k in (3, 5):
        m = ~g.day.isin(cnt.index[:k])
        rec(f"without the {k} days with most cells", g[m].reset_index(drop=True), sn[m].reset_index(drop=True), dry[m].reset_index(drop=True), "delay")
    last = days[-1]
    for per, m in (("15.11-30.11", g.day <= "2026-11-30"), (f"1.12-{last}", g.day > "2026-11-30")):
        rec(f"period {per}", g[m].reset_index(drop=True), sn[m].reset_index(drop=True), dry[m].reset_index(drop=True), "delay")
    # locked confirmation: only the days collected after the finding; confirmed if the 95 % interval is above 0
    m = g.day >= CONFIRM_FROM
    if m.any() and sn[m].any():
        args = (g[m].reset_index(drop=True), sn[m].reset_index(drop=True), dry[m].reset_index(drop=True), "delay")
        rec(f"CONFIRMATION {CONFIRM_FROM}..{last}, same hour (locked)", *args)
        rec(f"CONFIRMATION {CONFIRM_FROM}..{last}, raw (same station)", *args, keys=RAW)
        print("confirmation days with precipitation in frost:", sorted(g[m & sn].day.unique()), flush=True)
    else:
        print(f"CONFIRMATION: no precipitation-in-frost hours on or after {CONFIRM_FROM}", flush=True)
    rec("all days, raw (same station)", g, sn, dry, "delay", keys=RAW)
    for d in g.datasource.value_counts().index[:14]:
        m = g.datasource == d
        if sn[m].sum() > 40:
            rec(f"operator {d}", g[m].reset_index(drop=True), sn[m].reset_index(drop=True), dry[m].reset_index(drop=True), "delay")
    pl = []
    for sh in (-7, -5, -3, 3, 5, 7):   # the weather of another day at the same station and hour
        h = g.copy()
        h["day2"] = (pd.to_datetime(h.day) + pd.Timedelta(days=sh)).dt.strftime("%Y-%m-%d")
        w = g[["wx_site", "datasource", "day", "hour", "precip", "temp"]].rename(columns={"day": "day2", "precip": "p2", "temp": "t2"})
        h = h.merge(w, on=["wx_site", "datasource", "day2", "hour"]).reset_index(drop=True)
        ok = (h.precip < .05) | (h.temp > 1)      # the day itself is not snowy
        h = h[ok].reset_index(drop=True)
        rec(f"placebo: weather {sh:+d} days, own day not snowy", h, (h.p2 >= .1) & (h.t2 <= .5), (h.p2 < .05) & (h.t2 <= .5), "delay")
        rec(f"raw (same station): placebo: weather {sh:+d} days, own day not snowy", h, (h.p2 >= .1) & (h.t2 <= .5), (h.p2 < .05) & (h.t2 <= .5), "delay", keys=RAW)
    # the same checks compared inside the same station only (raw)
    R = "raw (same station): "
    for lo, hi in ((.1, .5), (.5, 1), (1, 2), (2, 30)):
        rec(f"{R}dose {lo}-{hi} mm/h", g, cold & (g.precip >= lo) & (g.precip < hi), dry, "delay", keys=RAW)
    for lo, hi in ((-30, -5), (-5, -2), (-2, .5), (.5, 2), (2, 12)):
        t = (g.temp > lo) & (g.temp <= hi)
        rec(f"{R}air temperature {lo}..{hi} C, wet vs dry", g, t & (g.precip >= .1), t & (g.precip < .05), "delay", keys=RAW)
    for y in ("entur_bias", "entur_mae"):
        rec(f"{R}Entur {y}", g, sn, dry, y, keys=RAW)
    rec(f"{R}rain > 1 C, delay", g, warm & (g.precip >= .1), warm & (g.precip < .05), "delay", keys=RAW)
    l1 = {d: effect(g[g.day != d].reset_index(drop=True), sn[g.day != d].reset_index(drop=True), dry[g.day != d].reset_index(drop=True), "delay", days, False, keys=RAW) for d in days}
    print(f"{R}leave one day out:", round(min(l1.values()), 1), round(max(l1.values()), 1), min(l1, key=l1.get))
    for k in (3, 5):
        m = ~g.day.isin(cnt.index[:k])
        rec(f"{R}without the {k} days with most cells", g[m].reset_index(drop=True), sn[m].reset_index(drop=True), dry[m].reset_index(drop=True), "delay", keys=RAW)
    for per, m in (("15.11-30.11", g.day <= "2026-11-30"), (f"1.12-{last}", g.day > "2026-11-30")):
        rec(f"{R}period {per}", g[m].reset_index(drop=True), sn[m].reset_index(drop=True), dry[m].reset_index(drop=True), "delay", keys=RAW)
    for d in g.datasource.value_counts().index[:14]:
        m = g.datasource == d
        if sn[m].sum() > 40:
            rec(f"{R}operator {d}", g[m].reset_index(drop=True), sn[m].reset_index(drop=True), dry[m].reset_index(drop=True), "delay", keys=RAW)
    pd.DataFrame(rows).to_csv(out / "snow_check.csv", index=False)


if __name__ == "__main__":
    main()
