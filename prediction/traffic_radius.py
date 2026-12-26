"""
How sensitive is the traffic gain to the radius around the stop (150 / 300 / 500 m)?

The dataset joins the nearest monitored road segment within 300 m. The nearest segment does not depend on the radius, only
whether it is used does, so 150 m is the 300 m data with segments farther than 150 m dropped, and 500 m needs the travel
times only for the stops whose nearest segment is 300-500 m away.

  --build   for those stops, the travel time at prediction time (newest observation, at most 30 min old, as in
            build_dataset) per day -> <data>/tt500_<day>.parquet
  --model   A = SIRI + calendar + network; B150, B300, B500 = A + traffic within that radius. MAE differences B - A (s,
            negative = better) on the holdout rows, for all rows and for bus / tram rows by the distance of their segment,
            paired bootstrap over trips

  PYTHONPATH=. .venv/bin/python -m prediction.traffic_radius --build --data prediction/data
  PYTHONPATH=. .venv/bin/python -m prediction.traffic_radius --model --data prediction/data --holdout-from 2026-12-06 --out prediction/results/traffic_radius
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from prediction import metrics, train
from prediction.build_dataset import REFERENCE, TRAFFIC_MAX_AGE_S, _haversine
from prediction.split import split_by_time

RADII = [150, 300, 500]
OLD_RADIUS = 300
KEYS = ["datasource", "trip_id", "data_frame_ref", "ord", "horizon_s", "t_pred"]
TT = ["tt_ratio", "tt_trend", "tt_seconds", "tt_dist_m"]
BASE = ["siri", "calendar", "network"]


def nearest_segments(data: str, max_m: int = max(RADII)) -> pd.DataFrame:
    """Nearest road segment of every stop in the data, if within max_m (same grid search as build_dataset, wider cells)."""
    cell_lat, cell_lon = 0.005, 0.01
    return duckdb.sql(f"""
        SELECT stop, location_id, dist_m FROM (
            SELECT d.stop, v.location_id, {_haversine('d.stop_lat', 'd.stop_lon', 'v.lat', 'v.lon')} AS dist_m,
                   row_number() OVER (PARTITION BY d.stop ORDER BY {_haversine('d.stop_lat', 'd.stop_lon', 'v.lat', 'v.lon')}) AS rn
            FROM (SELECT DISTINCT stop, stop_lat, stop_lon, floor(stop_lat / {cell_lat})::BIGINT AS ci, floor(stop_lon / {cell_lon})::BIGINT AS cj
                  FROM read_parquet('{data}/features_*.parquet') WHERE stop_lat IS NOT NULL) d
            CROSS JOIN (VALUES (-1), (0), (1)) a(di) CROSS JOIN (VALUES (-1), (0), (1)) b(dj)
            JOIN (SELECT location_id, lat, lon, floor(lat / {cell_lat})::BIGINT AS ci, floor(lon / {cell_lon})::BIGINT AS cj
                  FROM read_parquet('{REFERENCE}/traffic_vertices.parquet')) v ON v.ci = d.ci + a.di AND v.cj = d.cj + b.dj)
        WHERE rn = 1 AND dist_m <= {max_m}""").df()


def build(data: str, threads: int, memory: str) -> None:
    from api import files
    from prediction.s3db import connect
    seg = nearest_segments(data)
    covered = set(duckdb.sql(f"SELECT DISTINCT stop FROM read_parquet('{data}/features_*.parquet') WHERE tt_dist_m IS NOT NULL").df()["stop"])
    extra = seg[~seg["stop"].isin(covered)]  # 300-500 m, plus the few stops the narrower grid of build_dataset missed below 300 m
    print(f"stops with a segment within {max(RADII)} m: {len(seg)}, added by the {max(RADII)} m radius: {len(extra)} "
          f"({int((extra['dist_m'] <= OLD_RADIUS).sum())} of them below {OLD_RADIUS} m)", flush=True)
    con = connect(memory_limit=memory, threads=threads)
    con.register("extra_df", extra)
    con.execute("CREATE OR REPLACE TEMP TABLE extra AS SELECT * FROM extra_df")
    for f in sorted(Path(data).glob("features_*.parquet")):
        day = f.stem.removeprefix("features_")
        out = Path(data) / f"tt500_{day}.parquet"
        if out.exists():
            continue
        con.execute(f"""CREATE OR REPLACE TEMP TABLE rows AS
            SELECT {', '.join('r.' + k for k in KEYS)}, e.location_id, e.dist_m FROM read_parquet('{f}') r JOIN extra e ON e.stop = r.stop""")
        lo, hi = con.execute("SELECT min(t_pred), max(t_pred) FROM rows").fetchone()
        if lo is None:
            continue
        a = datetime.fromtimestamp(lo, timezone.utc) - timedelta(seconds=TRAFFIC_MAX_AGE_S + 600)
        b = datetime.fromtimestamp(hi, timezone.utc) + timedelta(minutes=10)
        tt_files = files.normalized_files("vegvesen_travel_times", a, b)
        if not tt_files:
            print(day, "no travel time files", flush=True)
            continue
        lst = "[" + ",".join(f"'{p}'" for p in tt_files) + "]"
        con.execute(f"""CREATE OR REPLACE TEMP TABLE tt AS
            SELECT location_id, epoch(period_end) AS ts, max(travel_time_sec) AS travel_time_sec,
                   arg_max(travel_time_trend, period_end) FILTER (WHERE travel_time_trend IS NOT NULL) AS trend,
                   max(free_flow_travel_time_sec) AS free_flow_sec
            FROM read_parquet({lst}, union_by_name=true)
            WHERE location_id IN (SELECT location_id FROM extra) AND epoch(period_end) BETWEEN {a.timestamp()} AND {b.timestamp()}
            GROUP BY location_id, epoch(period_end)""")
        con.execute(f"""COPY (
            SELECT {', '.join('r.' + k for k in KEYS)},
                   CASE WHEN r.t_pred - t.ts <= {TRAFFIC_MAX_AGE_S} THEN t.travel_time_sec / nullif(ff.f, 0) END AS tt_ratio,
                   CASE WHEN r.t_pred - t.ts <= {TRAFFIC_MAX_AGE_S}
                        THEN CASE t.trend WHEN 'increasing' THEN 1 WHEN 'decreasing' THEN -1 WHEN 'stable' THEN 0 END END AS tt_trend,
                   CASE WHEN r.t_pred - t.ts <= {TRAFFIC_MAX_AGE_S} THEN t.travel_time_sec END AS tt_seconds,
                   r.dist_m AS tt_dist_m
            FROM rows r
            ASOF LEFT JOIN (SELECT * FROM tt WHERE travel_time_sec IS NOT NULL) t ON r.location_id = t.location_id AND r.t_pred >= t.ts
            LEFT JOIN (SELECT location_id, max(free_flow_sec) AS f FROM tt GROUP BY location_id) ff ON ff.location_id = r.location_id
        ) TO '{out}' (FORMAT parquet)""")
        n, k = duckdb.sql(f"SELECT count(*), count(tt_ratio) FROM read_parquet('{out}')").fetchall()[0]
        print(f"{day}: {n} rows of {OLD_RADIUS}-{max(RADII)} m stops, {k} with a travel time", flush=True)


def with_radius(df: pd.DataFrame, extra: pd.DataFrame, radius: int) -> pd.DataFrame:
    """Copy of df whose traffic features are those of the nearest segment within radius."""
    out = df.copy()
    if radius > OLD_RADIUS:
        m = out[KEYS].merge(extra, on=KEYS, how="left")
        fill = out["tt_dist_m"].isna() & m["tt_dist_m"].notna()
        out.loc[fill, TT] = m.loc[fill, TT].values
    else:
        far = out["tt_dist_m"] > radius
        out.loc[far, TT] = np.nan
    return out


def model(data: str, holdout_from: str | None, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(data).glob("features_*.parquet"))
    hold_days = [d for d in days if d >= holdout_from] if holdout_from else days[-5:]
    train_days = [d for d in days if d not in hold_days]
    df = train.load(data, [(train_days, 4_000_000), (hold_days, 5_000_000)])
    df = df[df["exp_delay"].notna()].reset_index(drop=True)
    extra = duckdb.sql(f"SELECT * FROM read_parquet('{data}/tt500_*.parquet')").df().drop_duplicates(KEYS)
    hold = df[df["local_date"].isin(hold_days)].reset_index(drop=True)
    rest = df[~df["local_date"].isin(hold_days)].reset_index(drop=True)
    embargo = int(min(3 * 3600, 0.05 * (rest["aimed"].max() - rest["aimed"].min())))
    tr, va, _, _ = split_by_time(rest, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
    print(f"train {len(tr)}, val {len(va)}, holdout {len(hold)}", flush=True)

    preds = {}
    _, preds["A"], _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, BASE)
    print("A done", flush=True)
    H = {}
    for r in RADII:
        R, H[r] = with_radius(rest, extra, r), with_radius(hold, extra, r)
        cov_tr = float(R["tt_ratio"].notna().mean())
        _, preds[f"B{r}"], _ = train.fit_predict(R.iloc[tr], R.iloc[va], H[r], BASE + ["traffic"])
        print(f"B{r} done (train rows with traffic {cov_tr:.3%})", flush=True)

    bt = hold["mode"].isin(["bus", "tram"]).values
    d300 = hold["tt_dist_m"].where(hold["tt_ratio"].notna())
    added = (H[500]["tt_ratio"].notna() & d300.isna()).values
    bins = {"all holdout rows": np.ones(len(hold), bool),
            "bus/tram, segment 0-150 m": bt & (d300 <= 150).values,
            "bus/tram, segment 150-300 m": bt & ((d300 > 150) & (d300 <= 300)).values,
            "bus/tram, segment added by 500 m": bt & added,
            "bus/tram, any segment within 500 m": bt & H[500]["tt_ratio"].notna().values}
    rows = []
    for label, m in bins.items():
        sub = hold[m].reset_index(drop=True)
        row = {"rows": label, "n": int(m.sum()), "mae_entur": float(np.abs(sub["exp_delay"] - sub["target"]).mean()),
               "mae_A": float(np.abs(preds["A"][m] - sub["target"]).mean())}
        for r in RADII:
            d = metrics.paired_bootstrap(sub, preds[f"B{r}"][m], preds["A"][m], n_boot=2000)
            row[f"B{r}_vs_A"], row[f"B{r}_lo"], row[f"B{r}_hi"] = d["mae_diff"], d["ci_low"], d["ci_high"]
        rows.append(row)
        print(f"{label:38s} n={row['n']:8d} MAE A {row['mae_A']:6.2f} | "
              + " | ".join(f"B{r}-A {row[f'B{r}_vs_A']:+.2f} [{row[f'B{r}_lo']:+.2f},{row[f'B{r}_hi']:+.2f}]" for r in RADII), flush=True)
    cov = {f"holdout rows with traffic within {r} m": float(H[r]["tt_ratio"].notna().mean()) for r in RADII}
    pd.DataFrame(rows).to_csv(out / "traffic_radius.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"train_days": train_days, "holdout_days": hold_days, **cov}, indent=2))
    print(cov)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/traffic_radius")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--holdout-from", default=None)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--memory", default="6GB")
    args = ap.parse_args()
    if args.build:
        build(args.data, args.threads, args.memory)
    if args.model:
        model(args.data, args.holdout_from, Path(args.out))


if __name__ == "__main__":
    main()
