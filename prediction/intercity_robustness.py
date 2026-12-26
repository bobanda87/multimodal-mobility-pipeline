"""
Robustness of the Oslo -> long-distance links: by line, by day, weighted by trips, effective number of observations.

intercity_links.py compares Oslo -> far correlations with a control city (Trondheim) by size only. Here:

  trips     each 30-minute bin is the mean over TRIPS of the trip's mean delay in the bin (a long trip with many stops no
            longer counts more than a short one); `rows` keeps the old row weighting for comparison
  partial   r(Oslo, far | Trondheim): what Oslo explains of the far series beyond the national pattern that Trondheim
            also has. Interval by resampling whole days (the partial r is recomputed in each resample)
  by day    the same correlations inside each day; how many days Oslo is closer to the far series than Trondheim is
  leave one day out   range of the partial r when one day is dropped
  by line   far rail / bus lines with enough bins: r with Oslo, with Trondheim, and the partial r
  outside   the far series without the stops of the far trips inside the Oslo box (sensitivity: a train leaving Oslo
            shares the Oslo stops, and so the Oslo traffic, with the city series)
  rhythm    labelled check, not the main design: each series minus its mean of the same half hour on days of the same type
  n_eff     effective number of independent bins of a correlation of two autocorrelated series (Bartlett):
            n / (1 + 2 * sum_k rho_x(k) rho_y(k)), k = 1 .. 48 bins (one day)

Lag 0 and Oslo leading by 30 and 60 minutes.

  PYTHONPATH=. .venv/bin/python -m prediction.intercity_robustness --data prediction/data --out prediction/results/intercity_robustness
"""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from prediction.intercity_links import BIN, FAR_KM
from prediction.multimodal_links import BBOX, local_time

N_BOOT = 5000
MIN_LINE_BINS = 150
LAGS = [0, 1, 2]


def trip_bins(data: str, far_outside_oslo: bool = False) -> pd.DataFrame:
    """Mean delay per (series, line, trip, 30-minute bin); series as in intercity_links. far_outside_oslo drops the stops of the
    far trips that lie inside the Oslo box (a train leaving Oslo shares the Oslo stops with the city series)."""
    far_ok = f"AND NOT ({BBOX})" if far_outside_oslo else ""
    return duckdb.sql(f"""
        WITH rows AS (
            SELECT trip_id, datasource, mode, target, aimed, stop_lat, stop_lon, line_ref FROM read_parquet('{data}/features_*.parquet')
            WHERE horizon_s = 300 AND abs(target) < 3600),
        span AS (SELECT trip_id, sqrt(pow((max(stop_lat) - min(stop_lat)) * 111.32, 2)
                                      + pow((max(stop_lon) - min(stop_lon)) * 55.7, 2)) AS km FROM rows GROUP BY trip_id)
        SELECT (aimed // {BIN})::BIGINT AS b, trip_id, any_value(line_ref) AS line_ref,
               CASE WHEN datasource = 'RUT' AND mode IN ('bus', 'metro', 'tram') AND {BBOX} THEN 'city'
                    WHEN km >= {FAR_KM} AND mode = 'rail' {far_ok} THEN 'far_rail'
                    WHEN km >= {FAR_KM} AND mode = 'bus' {far_ok} THEN 'far_bus'
                    WHEN datasource = 'ATB' AND mode = 'bus' THEN 'control' END AS kind,
               avg(target) AS delay, count(*) AS n
        FROM rows JOIN span USING (trip_id) GROUP BY 1, 2, 4 HAVING kind IS NOT NULL""").df()


def series(t: pd.DataFrame, weight: str, min_n: dict) -> dict[str, pd.Series]:
    out = {}
    for k, g in t.groupby("kind"):
        if weight == "trips":
            s = g.groupby("b").agg(delay=("delay", "mean"), n=("trip_id", "size"))
        else:
            s = g.assign(w=g["delay"] * g["n"]).groupby("b").agg(w=("w", "sum"), n=("n", "sum"))
            s = s.assign(delay=s["w"] / s["n"])
        out[k] = s.loc[s["n"] >= min_n[weight][k], "delay"]
    return out


def frame(city: pd.Series, far: pd.Series, ctrl: pd.Series, lag: int, rhythm: bool = False) -> pd.DataFrame:
    """x = Oslo at t - lag, y = far at t, z = Trondheim at t. rhythm=True (labelled check, not the main design) subtracts from
    each series its mean of the same half hour of the day on days of the same type (weekday / weekend)."""
    x = city.copy()
    x.index = x.index + lag
    d = pd.concat({"x": x, "y": far, "z": ctrl}, axis=1).dropna()
    d = d.join(local_time(pd.Series(d.index * BIN, index=d.index)))
    if rhythm:
        slot = (d["how"] // 24 >= 5).astype(int) * 100 + (d["qow"] % 96) // 2
        d[["x", "y", "z"]] = d[["x", "y", "z"]] - d.groupby(slot)[["x", "y", "z"]].transform("mean")
    return d


def _stats(d: pd.DataFrame) -> np.ndarray:
    x, y, z = d["x"].values, d["y"].values, d["z"].values
    g = pd.DataFrame({"day": d["day"].values, "n": 1.0, "x": x, "y": y, "z": z, "xx": x * x, "yy": y * y, "zz": z * z,
                      "xy": x * y, "xz": x * z, "yz": y * z}).groupby("day").sum()
    return g.values


def _corrs(s: np.ndarray) -> tuple[float, float, float, float]:
    """r_xy, r_zy, r_xz and the partial r_xy.z from summed moments (columns as in _stats)."""
    n, sx, sy, sz, sxx, syy, szz, sxy, sxz, syz = s.T if s.ndim == 2 else s

    def r(sa, sb, saa, sbb, sab):
        den = np.sqrt((n * saa - sa * sa) * (n * sbb - sb * sb))
        return (n * sab - sa * sb) / np.where(den > 0, den, np.nan)
    rxy, rzy, rxz = r(sx, sy, sxx, syy, sxy), r(sz, sy, szz, syy, syz), r(sx, sz, sxx, szz, sxz)
    part = (rxy - rxz * rzy) / np.sqrt((1 - rxz ** 2) * (1 - rzy ** 2))
    return rxy, rzy, rxz, part


def boot(d: pd.DataFrame, seed: int = 0) -> dict:
    m = _stats(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), (N_BOOT, len(m)))
    W = np.zeros((N_BOOT, len(m)))
    np.add.at(W, (np.repeat(np.arange(N_BOOT), len(m)), idx.ravel()), 1)
    bs = W @ m
    est = _corrs(m.sum(axis=0))
    bt = _corrs(bs)
    out = {"bins": len(d), "days": len(m)}
    for name, e, b in zip(["r_oslo", "r_trondheim", "r_oslo_trondheim", "partial_oslo_given_trondheim"], est, bt):
        out[name] = float(e)
        out[name + "_lo"], out[name + "_hi"] = float(np.nanquantile(b, 0.025)), float(np.nanquantile(b, 0.975))
    out["oslo_minus_trondheim"] = float(est[0] - est[1])
    diff = bt[0] - bt[1]
    out["diff_lo"], out["diff_hi"] = float(np.nanquantile(diff, 0.025)), float(np.nanquantile(diff, 0.975))
    loo = [_corrs(np.delete(m, i, axis=0).sum(axis=0))[3] for i in range(len(m))]
    out["partial_leave_one_day_min"], out["partial_leave_one_day_max"] = float(np.nanmin(loo)), float(np.nanmax(loo))
    return out


def acf(s: pd.Series, kmax: int) -> np.ndarray:
    """Autocorrelation on the regular 30-minute grid (missing bins skipped pairwise)."""
    full = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1))
    v = full.values - np.nanmean(full.values)
    var = np.nanmean(v * v)
    out = []
    for k in range(1, kmax + 1):
        a, b = v[:-k], v[k:]
        ok = ~(np.isnan(a) | np.isnan(b))
        out.append(np.mean(a[ok] * b[ok]) / var if ok.sum() > 10 else 0.0)
    return np.array(out)


def n_eff(x: pd.Series, y: pd.Series, n: int, kmax: int = 48) -> float:
    return float(n / max(1.0, 1 + 2 * np.sum(acf(x, kmax) * acf(y, kmax))))


def by_day(d: pd.DataFrame) -> dict:
    rows = []
    for day, g in d.groupby("day"):
        if len(g) < 12:
            continue
        rows.append({"r_oslo": g["x"].corr(g["y"]), "r_trondheim": g["z"].corr(g["y"])})
    r = pd.DataFrame(rows).dropna()
    return {"days_used": len(r), "median_day_r_oslo": float(r["r_oslo"].median()), "median_day_r_trondheim": float(r["r_trondheim"].median()),
            "days_oslo_closer": int((r["r_oslo"] > r["r_trondheim"]).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/intercity_robustness")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = trip_bins(args.data)
    t_out = trip_bins(args.data, far_outside_oslo=True)
    print(t.groupby("kind").agg(trips=("trip_id", "nunique"), lines=("line_ref", "nunique"), trip_bins=("b", "size")).to_string(), flush=True)
    min_n = {"rows": {"city": 20, "far_rail": 3, "far_bus": 3, "control": 3}, "trips": {"city": 5, "far_rail": 2, "far_bus": 2, "control": 2}}

    rows = []
    runs = [("all stops", t, "rows", False), ("all stops", t, "trips", False), ("far stops outside Oslo", t_out, "trips", False),
            ("far stops outside Oslo, daily rhythm removed (check)", t_out, "trips", True)]
    for variant, tt, weight, rhythm in runs:
        S = series(tt, weight, min_n)
        for far in ["far_rail", "far_bus"]:
            for lag in LAGS:
                d = frame(S["city"], S[far], S["control"], lag, rhythm)
                r = {"variant": variant, "weight": weight, "far": far, "oslo_leads_by_min": lag * BIN // 60, **boot(d), **by_day(d)}
                r["n_eff_oslo_far"] = n_eff(S["city"], S[far], len(d))
                r["n_eff_trondheim_far"] = n_eff(S["control"], S[far], len(d))
                rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(out / "intercity_robustness.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = ["variant", "weight", "far", "oslo_leads_by_min", "bins", "days", "r_oslo", "r_trondheim", "r_oslo_trondheim", "oslo_minus_trondheim", "diff_lo", "diff_hi",
            "partial_oslo_given_trondheim", "partial_oslo_given_trondheim_lo", "partial_oslo_given_trondheim_hi",
            "partial_leave_one_day_min", "partial_leave_one_day_max", "days_oslo_closer", "days_used", "n_eff_oslo_far"]
    print("\nOSLO vs FAR, controlled by TRONDHEIM\n", res[cols].round(3).to_string(index=False), flush=True)

    S = series(t, "trips", min_n)
    lines = []
    for far in ["far_rail", "far_bus"]:
        g = t[t["kind"] == far]
        for line, gl in g.groupby("line_ref"):
            s = gl.groupby("b")["delay"].mean()
            d = frame(S["city"], s, S["control"], 0)
            if len(d) < MIN_LINE_BINS or d["day"].nunique() < 10:
                continue
            lines.append({"far": far, "line_ref": line, "trips": gl["trip_id"].nunique(), **boot(d)})
    L = pd.DataFrame(lines)
    L.to_csv(out / "intercity_by_line.csv", index=False)
    summ = L.groupby("far").agg(lines=("line_ref", "size"), median_r_oslo=("r_oslo", "median"), median_r_trondheim=("r_trondheim", "median"),
                                lines_oslo_closer=("oslo_minus_trondheim", lambda v: int((v > 0).sum())),
                                median_partial=("partial_oslo_given_trondheim", "median"),
                                partial_ci_above_0=("partial_oslo_given_trondheim_lo", lambda v: int((v > 0).sum())),
                                partial_ci_below_0=("partial_oslo_given_trondheim_hi", lambda v: int((v < 0).sum()))).reset_index()
    summ.to_csv(out / "intercity_by_line_summary.csv", index=False)
    print("\nBY LINE (lag 0, trip weighted)\n", summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
