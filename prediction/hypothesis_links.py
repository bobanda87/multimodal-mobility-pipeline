"""
Further links that bear on the six hypotheses and were not tested before (exploratory; chosen for a mechanism, listed here
before the run, all of them reported whatever the result).

  H1  load         hourly volume of SIRI events vs the mean duration of the Lambda functions (CloudWatch)
  H2  alignment    weather stations: correlation of simultaneous readings by distance (is the nearest station a fair proxy?);
                   road travel time vs the delay of buses at the same stop, correctly timed and shifted by hours (does the time join matter?)
  H3  weather_no   precipitation and frost vs the delay of buses in ALL of Norway, by the station nearest to the stop: many more wet
                   days than Oslo alone. Compared inside the same station (raw), and also inside the same station x day type x hour (matched;
                   the locked design of the snow test). Regimes, rail, share late, p90 and the Entur error are given both ways
  H4  corridor     bus - tram comovement in Oslo (trams share streets); congestion vs
                   the delay of road modes and of rail modes (difference tested); raw is the main design, the same with the
                   daily rhythm removed (mean of the same day type and hour on the other days) is a labelled check
  H5  chronic      is the ranking of lines and stops by delay the same in two separate halves of the period?
  H5  along        how the delay grows along a trip, per mode and part of the week
  H6  persistence  the last known delay vs the delay 5 / 15 / 30 minutes ahead; the size of the Entur error vs precipitation

95% intervals: bootstrap of whole days (lines / stations where the unit is a line / station pair). `first` and `last` are the same
estimate on the days up to --split and after it, a look at stability, not an independent confirmation.

  PYTHONPATH=. .venv/bin/python -W ignore -m prediction.hypothesis_links --out prediction/results/final_2026-12-10/hypothesis_links
"""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from prediction.fdr_correction import approx_p, bh_q
from prediction.mode_regimes import panel
from prediction.multimodal_links import rhythm_removed, rhythm_slot

NB = 2000
SPLIT = "2026-12-05"
WET = "(wx_dist_km <= 15 AND wx_age_s <= 7200 AND wx_precip <= 30)"
TMP = "(wx_dist_km <= 15 AND wx_age_s <= 7200 AND wx_air_temp > -35)"
ROWS: list[dict] = []
con = duckdb.connect()


def add(hyp, test, row, est, lo, hi, n="", first=np.nan, last=np.nan, unit="r", headline=False):
    ROWS.append(dict(hypothesis=hyp, test=test, row=row, unit=unit, estimate=est, lo=lo, hi=hi, n=n, first=first, last=last, headline=headline))
    print(f"{hyp} {test:12s} {row:75s} {est:8.3f} [{lo:8.3f};{hi:8.3f}] n={n} | {first:.3f} / {last:.3f}", flush=True)


def weights(n, nb=NB):
    rng = np.random.default_rng(0)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(nb)]).astype(float)


def r_sum(s):
    n, x, y, xx, yy, xy = np.moveaxis(np.atleast_2d(s), -1, 0)
    with np.errstate(all="ignore"):
        return (n * xy - x * y) / np.sqrt((n * xx - x * x) * (n * yy - y * y))


def day_stats(x, y, day, days):
    ok = np.isfinite(x) & np.isfinite(y)
    f = pd.DataFrame(dict(d=np.asarray(day)[ok], n=1.0, x=x[ok], y=y[ok]))
    f["xx"], f["yy"], f["xy"] = f.x ** 2, f.y ** 2, f.x * f.y
    return f.groupby("d").sum().reindex(days).fillna(0).values


def corr(hyp, test, row, S, days, headline=False):
    S, d = np.asarray(S, float), np.array(days)
    b = r_sum(weights(len(d)) @ S)
    add(hyp, test, row, r_sum(S.sum(0))[0], *np.nanquantile(b, [.025, .975]), n=int(S[:, 0].sum()),
        first=r_sum(S[d <= SPLIT].sum(0))[0], last=r_sum(S[d > SPLIT].sum(0))[0], headline=headline)
    return b


# ---------------------------------------------------------------- H3
def weather_no(F):
    con.execute(f"""CREATE OR REPLACE TEMP TABLE c AS
        SELECT wx_site, datasource, mode, local_date AS day, hour, count(*) n,
               avg(target) delay, 100 * avg((target > 180)::INT) late3, quantile_cont(target, 0.9) p90,
               avg(abs(target - exp_delay)) entur_mae,
               avg(CASE WHEN {WET} THEN wx_precip END) precip, avg(CASE WHEN {TMP} THEN wx_air_temp END) temp,
               avg(CASE WHEN wx_dist_km <= 15 AND wx_wind < 40 THEN wx_wind END) wind
        FROM {F} WHERE horizon_s = 300 AND abs(target) < 3600 AND hour BETWEEN 6 AND 21 AND mode IN ('bus','rail') AND wx_site IS NOT NULL
          AND wx_site NOT IN ('629028','1529017','1629006','1829028')
        GROUP BY ALL HAVING count(*) >= 15""")
    g = con.execute("SELECT * FROM c WHERE precip IS NOT NULL AND temp IS NOT NULL").df()
    g["we"] = (pd.to_datetime(g.day).dt.dayofweek >= 5).astype(int)
    g["rush"] = (g.we == 0) & (g.hour.between(7, 9) | g.hour.between(15, 17))
    days = sorted(g.day.unique())
    W = weights(len(days), 1000)
    dry = g.precip < 0.05
    conds = {"rain (>=0.1 mm/h, >1 C)": ((g.precip >= .1) & (g.temp > 1), dry & (g.temp > 1)),
             "heavier rain (>=1 mm/h, >1 C)": ((g.precip >= 1) & (g.temp > 1), dry & (g.temp > 1)),
             "precipitation in frost (>=0.1 mm/h, <=0.5 C)": ((g.precip >= .1) & (g.temp <= .5), dry & (g.temp <= .5)),
             "dry frost (<=-3 C)": (dry & (g.temp <= -3), dry & (g.temp > 1))}
    areas = {"Norway": np.ones(len(g), bool), "Oslo (RUT)": g.datasource == "RUT", "Bergen (SKY)": g.datasource == "SKY",
             "Stavanger (KOL)": g.datasource == "KOL", "Trondheim (ATB)": g.datasource == "ATB", "Norway without Oslo": g.datasource != "RUT"}

    def effect(f, ex, ref, y, matched):
        key = ["wx_site", "datasource"] + (["we", "hour"] if matched else [])
        f = f[ex | ref].copy()
        f["e"] = ex[ex | ref].values
        f["s"] = f.groupby(key).ngroup()
        di = f.day.map({d: i for i, d in enumerate(days)}).values
        ns = f.s.max() + 1
        M = {}
        for e in (True, False):
            k = f.e.values == e
            for nm, v in (("n", np.ones(k.sum())), ("y", f[y].values[k])):
                a = np.zeros((ns, len(days)))
                np.add.at(a, (f.s.values[k], di[k]), v)
                M[e, nm] = a
        keep = (M[True, "n"].sum(1) > 0) & (M[False, "n"].sum(1) > 0)
        M = {k: v[keep] for k, v in M.items()}

        def est(w):  # w: days x B
            nE, yE, nR, yR = (M[k] @ w for k in ((True, "n"), (True, "y"), (False, "n"), (False, "y")))
            ok = (nE > 0) & (nR > 0)
            with np.errstate(all="ignore"):
                dif = np.where(ok, yE - nE * yR / np.where(nR > 0, nR, 1), 0)
                return dif.sum(0) / np.where(ok, nE, 0).sum(0)
        d = np.array(days)
        one = lambda m: est(m.astype(float)[:, None])[0]
        cells = f[f.e]
        return est(np.ones((len(days), 1)))[0], *np.nanquantile(est(W.T), [.025, .975]), int(M[True, "n"].sum()), cells.day.nunique(), one(d <= SPLIT), one(d > SPLIT)

    def run(mask, ex, ref, y, matched, label, headline=False, unit="s"):
        f = g[mask]
        e, r = ex[mask], ref[mask]
        if e.sum() < 40:
            return
        est, lo, hi, n, nd, a, b = effect(f, e, r, y, matched)
        add("H3", "weather_no", label, est, lo, hi, n=f"{n} station-hours, {nd} days", first=a, last=b, unit=unit, headline=headline)

    bus = (g["mode"] == "bus").values
    for matched in (True, False):
        tag = "matched hour" if matched else "raw"
        for cn, (ex, ref) in conds.items():
            for an, am in areas.items():
                run(bus & am, ex, ref, "delay", matched, f"bus | {an} | {cn} | {tag}", headline=matched and an == "Norway")
    for cn, (ex, ref) in conds.items():
        run((g["mode"] == "rail").values, ex, ref, "delay", True, f"rail | Norway | {cn} | matched hour", headline=True)
        for rn, rm in {"weekday rush": g.rush, "weekday other": ~g.rush & (g.we == 0), "weekend": g.we == 1}.items():
            run(bus & rm, ex, ref, "delay", True, f"bus | Norway, {rn} | {cn} | matched hour")
        run(bus, ex, ref, "late3", True, f"bus | Norway | {cn} | share late >3 min (pp)", unit="pp")
        run(bus, ex, ref, "p90", True, f"bus | Norway | {cn} | 90th percentile of delay")
        run(bus, ex, ref, "entur_mae", True, f"H6: bus | Norway | {cn} | Entur absolute error (s)", headline=True)
    # the same rows compared inside the same station only (raw); not headline, so the FDR family is unchanged
    for cn, (ex, ref) in conds.items():
        run((g["mode"] == "rail").values, ex, ref, "delay", False, f"rail | Norway | {cn} | raw")
        for rn, rm in {"weekday rush": g.rush, "weekday other": ~g.rush & (g.we == 0), "weekend": g.we == 1}.items():
            run(bus & rm, ex, ref, "delay", False, f"bus | Norway, {rn} | {cn} | raw")
        run(bus, ex, ref, "late3", False, f"bus | Norway | {cn} | share late >3 min (pp), raw", unit="pp")
        run(bus, ex, ref, "p90", False, f"bus | Norway | {cn} | 90th percentile of delay, raw")
        run(bus, ex, ref, "entur_mae", False, f"H6: bus | Norway | {cn} | Entur absolute error (s), raw")


# ---------------------------------------------------------------- H4
def corridor(F, days):
    def pan(where, n=10):
        d = con.execute(f"""SELECT local_date AS day, (aimed//900)::BIGINT bin, mode, avg(target) y, count(*) n FROM {F}
            WHERE horizon_s = 300 AND abs(target) < 3600 AND hour BETWEEN 6 AND 21 AND {where} GROUP BY ALL HAVING count(*) >= {n}""").df()
        return d.pivot_table(index=["day", "bin"], columns="mode", values="y").reset_index()
    o = pan("datasource = 'RUT' AND stop_lat BETWEEN 59.85 AND 60.0 AND stop_lon BETWEEN 10.6 AND 10.95")
    corr("H4", "corridor", "Oslo bus - tram (shared streets)", day_stats(o.bus.values, o.tram.values, o.day, days), days)
    # Bergen: is the light rail in the table? (no: its rows have no usable mode, so Oslo cannot be compared with Bergen)
    q = con.execute(f"SELECT mode, line_ref, count(*) n, avg(target) d FROM {F} WHERE horizon_s=300 AND datasource IN ('SKY','ATB') AND (mode IS NULL OR mode NOT IN ('bus','ferry')) GROUP BY ALL ORDER BY n DESC LIMIT 6").df()
    print(q.to_string())

    g = panel("prediction/data", days)
    tt = con.execute(f"""SELECT (aimed//900)::BIGINT AS bin, avg(tt_ratio) tt FROM {F} WHERE horizon_s = 300 AND tt_ratio IS NOT NULL AND tt_dist_m <= 300
        AND stop_lat BETWEEN 59.8 AND 60.0 AND stop_lon BETWEEN 10.5 AND 11.0 AND mode IN ('bus','tram') GROUP BY 1 HAVING count(*) >= 10""").df()
    g["day"] = g["day"].astype(str).str[:10]
    g = g.merge(tt, on="bin", how="left")
    # check, not the main design: every series minus its mean of the same day type and hour on the other days
    gr = rhythm_removed(g, ["tt", "bus", "tram", "metro", "rail"], rhythm_slot(g))
    keep = g.hour.between(6, 21)
    g, gr = g[keep], gr[keep]
    rush = (g.dow < 5) & (g.hour.between(7, 9) | g.hour.between(15, 17))
    for tag, frame in (("", g), (" | daily rhythm removed (check)", gr)):
        for rn, m in {"all": np.ones(len(g), bool), "weekday rush": rush, "weekday other": (g.dow < 5) & ~rush, "weekend": g.dow >= 5}.items():
            B = {}
            f = frame[m]
            head = rn == "all" and not tag
            for md in ["bus", "tram", "metro", "rail"]:
                S = day_stats(f.tt.values, f[md].values, f.day, days)
                B[md] = (r_sum(S.sum(0))[0], corr("H4", "congestion", f"road travel time ratio vs {md} delay | {rn}{tag}", S, days, headline=head))
            e = np.mean([B["bus"][0], B["tram"][0]]) - np.mean([B["metro"][0], B["rail"][0]])
            b = (B["bus"][1] + B["tram"][1]) / 2 - (B["metro"][1] + B["rail"][1]) / 2
            add("H4", "congestion", f"DIFFERENCE road modes - rail modes | {rn}{tag}", e, *np.nanquantile(b, [.025, .975]), headline=head)



# ---------------------------------------------------------------- H5
def chronic(F, days):
    half = days[len(days) // 2]
    for unit, where, minn in (("line_ref", "mode = 'bus'", 300), ("line_ref", "mode = 'bus' AND datasource = 'RUT'", 300), ("line_ref", "mode = 'rail'", 100),
                              ("stop", "mode = 'bus' AND datasource = 'RUT'", 100)):
        d = con.execute(f"""SELECT {unit} u, (local_date >= '{half}')::INT h, avg(target) y, count(*) n FROM {F}
            WHERE horizon_s = 300 AND abs(target) < 3600 AND {where} GROUP BY ALL HAVING count(*) >= {minn}""").df().pivot(index="u", columns="h", values="y").dropna()
        rk = d.rank()
        rng = np.random.default_rng(0)
        b = [rk.iloc[i].corr(method="spearman").iloc[0, 1] for i in (rng.integers(0, len(rk), len(rk)) for _ in range(500))]
        top = lambda c: set(d[c].nlargest(max(len(d) // 10, 1)).index)
        ov = len(top(0) & top(1)) / len(top(0))
        add("H5", "chronic", f"Spearman of {unit} mean delay, {where}: first vs second half", d.corr(method="spearman").iloc[0, 1], *np.quantile(b, [.025, .975]), n=len(d), headline=True)
        add("H5", "chronic", f"   share of the worst 10% that stays in the worst 10% ({unit}, {where})", ov, np.nan, np.nan, n=len(top(0)), unit="share")


def along(F, days):
    q = con.execute(f"""
        WITH a AS (SELECT local_date AS day, mode, ord, target, (hour BETWEEN 7 AND 9 OR hour BETWEEN 15 AND 17) pk, dow, datasource||trip_id||data_frame_ref AS t FROM {F}
                   WHERE horizon_s = 300 AND abs(target) < 3600 AND datasource IN ('RUT','VYG') AND mode IN ('bus','tram','metro','rail')),
        s AS (SELECT any_value(day) AS day, mode, t, avg(pk::INT) pk, any_value(dow) dow, regr_slope(target, ord) b, count(*) n FROM a GROUP BY mode, t HAVING count(*) >= 8)
        SELECT mode, day, pk > 0.5 AS pk, avg(b) b, count(*) n FROM s GROUP BY ALL""").df()
    q["we"] = pd.to_datetime(q.day).dt.dayofweek >= 5
    W = weights(len(days))
    for md, f in q.groupby("mode"):
        for rn, m in {"weekday rush": ~f.we & f.pk, "weekday other": ~f.we & ~f.pk, "weekend": f.we}.items():
            z = f[m].assign(s=lambda x: x.b * x.n).groupby("day")[["s", "n"]].sum().reindex(days).fillna(0).values
            b = (W @ z[:, 0]) / (W @ z[:, 1])
            add("H5", "along", f"{md}: delay growth per stop (s) | {rn}", z[:, 0].sum() / z[:, 1].sum(), *np.nanquantile(b, [.025, .975]), n=int(z[:, 1].sum()), unit="s/stop", headline=rn == "weekday rush")


# ---------------------------------------------------------------- H6
def persistence(F, days):
    d = con.execute(f"""SELECT local_date AS day, mode, horizon_s h, (hour BETWEEN 7 AND 9 OR hour BETWEEN 15 AND 17) pk, count(*) n, sum(last_delay) x, sum(target) y, sum(last_delay*last_delay) xx,
          sum(target*target) yy, sum(last_delay*target) xy FROM {F} WHERE abs(target) < 3600 AND abs(last_delay) < 3600 AND since_last_s >= 0 AND mode IN ('bus','tram','metro','rail') GROUP BY ALL""").df()
    c = ["n", "x", "y", "xx", "yy", "xy"]
    for md in ["bus", "tram", "metro", "rail"]:
        for h in (300, 900, 1800):
            S = d[(d["mode"] == md) & (d.h == h)].groupby("day")[c].sum().reindex(days).fillna(0).values.astype(float)
            corr("H6", "persistence", f"last known delay vs delay {h // 60} min ahead | {md}, Norway", S, days, headline=True)


# ---------------------------------------------------------------- H2
def alignment(F, days):
    xy = con.execute(f"SELECT wx_site s, arg_min(stop_lat, wx_dist_km) la, arg_min(stop_lon, wx_dist_km) lo, min(wx_dist_km) d FROM {F} WHERE horizon_s=300 AND wx_site IS NOT NULL GROUP BY 1 HAVING min(wx_dist_km) < 3").df().set_index("s")
    w = con.execute(f"""SELECT wx_site s, (t_pred//3600)::BIGINT h, avg(CASE WHEN {TMP.replace('wx_dist_km <= 15 AND ','')} THEN wx_air_temp END) temp,
        avg(CASE WHEN wx_age_s <= 7200 AND wx_precip <= 30 THEN wx_precip END) precip FROM {F} WHERE horizon_s=300 AND wx_site IS NOT NULL
        AND wx_site NOT IN ('629028','1529017','1629006','1829028') GROUP BY ALL""").df()
    for v in ("temp", "precip"):
        p = w.pivot(index="h", columns="s", values=v)
        p = p[[c for c in p if c in xy.index and p[c].notna().sum() > 200 and p[c].std() > 0]]
        # anomalies: take out the national mean of the hour, so that the season / daily cycle common to all is not counted
        C = p.corr(min_periods=150)
        a = xy.loc[p.columns]
        la, lo = np.radians(a.la.values), np.radians(a.lo.values)
        D = 6371 * np.sqrt((la[:, None] - la) ** 2 + (np.cos(la)[:, None] * (lo[:, None] - lo)) ** 2)
        iu = np.triu_indices(len(a), 1)
        r, dd = C.values[iu], D[iu]
        rng = np.random.default_rng(0)
        for l, u in ((0, 5), (5, 15), (15, 50), (50, 150), (150, 2000)):
            z = r[(dd >= l) & (dd < u) & np.isfinite(r)]
            if len(z) > 5:
                b = [np.median(rng.choice(z, len(z))) for _ in range(500)]
                add("H2", "alignment", f"{v}: stations {l}-{u} km apart, median r", np.median(z), *np.quantile(b, [.025, .975]), n=len(z), headline=(l, u) == (5, 15))
    d = con.execute(f"""SELECT local_date AS day, stop, (aimed//900)::BIGINT bin, hour, avg(target) y, avg(tt_ratio) tt FROM {F} WHERE horizon_s=300 AND mode='bus' AND tt_ratio IS NOT NULL
        AND abs(target)<3600 GROUP BY ALL""").df()
    k = d.groupby("stop").y.transform("size") >= 100
    d = d[k]
    for c in ("y", "tt"):
        d[c + "0"] = d[c] - d.groupby("stop")[c].transform("mean")
    base = d[["stop", "bin", "y0", "day"]]
    for sh in (0, 1, 2, 4, 8, 12, 24):   # quarters of an hour
        t = d[["stop", "bin", "tt0"]].assign(bin=lambda x: x.bin + sh)
        m = base.merge(t, on=["stop", "bin"])
        corr("H2", "alignment", f"same-stop road travel time ratio vs bus delay, travel time read {15 * sh} min earlier", day_stats(m.y0.values, m.tt0.values, m.day, days), days, headline=sh == 0)


# ---------------------------------------------------------------- H1
def load(F, days):
    import boto3
    from prediction.scalability_report import insights
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=14)
    ses = boto3.Session(profile_name="sam-deployer", region_name="eu-north-1")   # the collector key of .env may not read logs
    logs, cf = ses.client("logs"), ses.client("cloudformation")
    vol = con.execute(f"SELECT (aimed//3600)::BIGINT h, any_value(local_date) AS day, count(*)::DOUBLE v FROM {F} WHERE horizon_s=300 GROUP BY 1").df()
    for stack in ("phd-collectors", "phd-normalizer"):
        for r in cf.list_stack_resources(StackName=stack)["StackResourceSummaries"]:
            if r["ResourceType"] != "AWS::Logs::LogGroup":
                continue
            try:
                d = insights(logs, [r["PhysicalResourceId"]], "filter @type = 'REPORT' | stats avg(@duration) as ms, count() as n by bin(1h) as t", start, end)
            except Exception as e:  # noqa: BLE001
                print(r["LogicalResourceId"], e)
                continue
            if len(d) < 100:
                continue
            d["h"] = pd.to_datetime(d.t).astype("datetime64[s]").astype("int64") // 3600
            m = d.merge(vol, on="h")
            x, y = m.v.values, pd.to_numeric(m.ms).values / 1000
            dd = sorted(m.day.unique())
            corr("H1", "load", f"hourly national SIRI events vs duration of {r['LogicalResourceId'].removesuffix('LogGroup')}", day_stats(x, y, m.day, dd), dd, headline=True)
            lo_, hi_ = y[x <= np.quantile(x, .2)].mean(), y[x >= np.quantile(x, .8)].mean()
            print(f"      duration in the quietest fifth {lo_:.2f} s, the busiest fifth {hi_:.2f} s; volume ratio {x[x >= np.quantile(x, .8)].mean() / x[x <= np.quantile(x, .2)].mean():.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path("prediction/data").glob("features_*.parquet"))
    days = [f.stem.removeprefix("features_") for f in files]
    F = "read_parquet('prediction/data/features_*.parquet')"
    con.execute("SET memory_limit='6GB'; SET threads=4")
    for nm, fn in (("load", load), ("alignment", alignment), ("weather_no", None), ("corridor", corridor), ("chronic", chronic), ("along", along), ("persistence", persistence)):
        if a.only and nm not in a.only.split(","):
            continue
        try:
            weather_no(F) if nm == "weather_no" else fn(F, days)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAILED", nm, e)
        t = pd.DataFrame(ROWS)
        t.to_csv(out / f"hypothesis_links{'_' + a.only if a.only else ''}.csv", index=False)
    t["q"] = np.nan
    k = t.headline & t.lo.notna()
    t.loc[k, "q"] = bh_q(approx_p(t.loc[k, "estimate"], t.loc[k, "lo"], t.loc[k, "hi"]))
    t.to_csv(out / f"hypothesis_links{'_' + a.only if a.only else ''}.csv", index=False)
    print("\nHEADLINE ROWS")
    print(t[k].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
