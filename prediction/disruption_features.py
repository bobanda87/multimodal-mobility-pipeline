"""
Announced disruptions as inputs: Entur service alerts and Vegvesen road situations (roadworks, lane closures, accidents).

Both are collected but were thrown away by the normaliser (Vegvesen situations became a bare count per minute without
a place). This reads them from the raw files and joins them to every prediction row without looking into the future:

  alerts      Entur alerts name a trip, a line or a stop. A row gets four flags: an alert for this trip at this stop,
              for this trip anywhere, for this line at this stop, for this stop (any line). An alert counts only if it
              had been seen (first fetch) and was active at the prediction time.
  situations  Vegvesen situation records have a place, a type, a severity, the lanes restricted and a validity period.
              A row gets the number of active situations within 500 m of the stop, how many of them are roadworks,
              the largest number of lanes restricted, and a flag for speed management / rerouting within 1 km.
              Only the overall validity period is used (recurring daily time windows are ignored), so planned
              roadworks may be counted at night when they are not active: the model sees that through the hour.

Models (LightGBM, trained on the earlier days, tested on the later days): A = SIRI + clock (hour, weekday, minute of
the day), B = A + alerts, C = A + situations, D = A + both. Paired bootstrap over trips; also the bias of A (actual
minus predicted delay) on the rows that carry a flag, which says where the information is.

  PYTHONPATH=. .venv/bin/python -m prediction.disruption_features --data prediction/data --holdout-from 2026-11-28
"""
import argparse
import json
from pathlib import Path

import boto3
import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from prediction import metrics, train
from prediction.split import split_by_time
from prediction.s3db import BUCKET, connect
from prediction.traffic_placebo import add_clock

SITUATION_SNAPSHOTS_PER_DAY = 6
GROUPS = {
    "clock": ["minute_of_day"],
    "alerts": ["al_trip_stop", "al_trip", "al_line_stop", "al_stop"],
    "situations": ["sit_n500", "sit_works500", "sit_lanes500", "sit_speed_reroute1k"],
}


def alerts_table(days: list[str], cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    con = connect()
    raw = con.execute(f"""
        SELECT entity_id, informed_entities, any_value(active_start) AS st, any_value(active_end) AS en,
               min(fetched_at) AS first_seen, any_value(header_text) AS header
        FROM read_parquet([{",".join(f"'s3://{BUCKET}/data/parquet/entur_national/{d}/alerts_*.parquet'" for d in days)}],
                          union_by_name=true)
        GROUP BY entity_id, informed_entities""").df()
    rows = []
    for r in raw.itertuples():
        for e in json.loads(r.informed_entities):
            rows.append({"entity_id": r.entity_id, "trip_id": e.get("trip_id"), "stop_id": e.get("stop_id"),
                         "route_id": e.get("route_id"), "st": r.st, "en": r.en, "first_seen": r.first_seen, "header": r.header})
    out = pd.DataFrame(rows)
    for c in ("st", "en", "first_seen"):  # ints mixed with None are object columns, which DuckDB reads as VARCHAR
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["en"] = out["en"].where(out["en"] < 4e9, 4e9)
    out.to_parquet(cache)
    return out


def situations_table(days: list[str], cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    s3 = boto3.client("s3")
    keys = []
    for d in days:
        names = sorted(o["Key"] for p in s3.get_paginator("list_objects_v2").paginate(
            Bucket=BUCKET, Prefix=f"data/parquet/vegvesen/{d}/traffic_situations_") for o in p.get("Contents", []))
        keys += names[:: max(1, len(names) // SITUATION_SNAPSHOTS_PER_DAY)][:SITUATION_SNAPSHOTS_PER_DAY]
    listed = ",".join(f"'s3://{BUCKET}/{k}'" for k in keys)
    sit = connect().execute(f"""
        SELECT "@id" AS sit_id, any_value("@xsi:type") AS kind, any_value("ns12:severity") AS severity,
               any_value("ns12:impact.ns12:numberOfLanesRestricted") AS lanes,
               any_value("ns12:validity.validityTimeSpecification.overallStartTime") AS os,
               any_value("ns12:validity.validityTimeSpecification.overallEndTime") AS oe,
               any_value("ns12:validity.validityTimeSpecification.validPeriod.startOfPeriod") AS ps,
               any_value("ns12:validity.validityTimeSpecification.validPeriod.endOfPeriod") AS pe,
               any_value(list_filter("ns12:locationReference.ns8:locationContainedInGroup",
                                     lambda x: x."ns8:coordinatesForDisplay" IS NOT NULL)[1]."ns8:coordinatesForDisplay") AS coord,
               min(filename) AS first_file
        FROM read_parquet([{listed}], union_by_name=true, filename=true) GROUP BY "@id\"""").df()
    sit = sit[sit["coord"].notna()].copy()
    sit["lat"] = sit["coord"].map(lambda c: float(c["ns8:latitude"]))
    sit["lon"] = sit["coord"].map(lambda c: float(c["ns8:longitude"]))
    sit["lanes"] = pd.to_numeric(sit["lanes"], errors="coerce").fillna(0)
    t = lambda a, b: pd.to_datetime(sit[a].where(sit[a].notna(), sit[b]), utc=True, errors="coerce").astype("int64") // 10**9
    sit["t0"], sit["t1"] = t("ps", "os"), t("pe", "oe")
    sit["seen"] = pd.to_datetime(sit["first_file"].str.extract(r"vegvesen/(\d{4}-\d{2}-\d{2})/")[0], utc=True).astype("int64") // 10**9
    sit = sit.drop(columns=["coord", "first_file", "os", "oe", "ps", "pe"])
    sit.to_parquet(cache)
    return sit


def alert_features(df: pd.DataFrame, alerts: pd.DataFrame) -> pd.DataFrame:
    """Four flags, each = at least one alert seen and active at t_pred for the given key (a DuckDB join: the alerts of
    one stop or line are many, a join in pandas would build every combination in memory)."""
    con = duckdb.connect()
    con.register("r", df[["trip_id", "stop", "line_ref", "t_pred"]].reset_index(names="row"))
    con.register("a", alerts[["trip_id", "stop_id", "route_id", "st", "en", "first_seen"]].drop_duplicates())
    when = "a.first_seen <= r.t_pred AND a.st <= r.t_pred AND r.t_pred <= a.en"
    out = pd.DataFrame(index=df.index)
    for name, cond in [("al_trip_stop", "r.trip_id = a.trip_id AND r.stop = a.stop_id"), ("al_trip", "r.trip_id = a.trip_id"),
                       ("al_line_stop", "r.line_ref = a.route_id AND r.stop = a.stop_id"), ("al_stop", "r.stop = a.stop_id")]:
        hit = con.execute(f"SELECT DISTINCT r.row FROM r JOIN a ON {cond} AND {when}").df()["row"].values
        out[name] = 0
        out.loc[hit, name] = 1
    return out


def situation_features(df: pd.DataFrame, sit: pd.DataFrame) -> pd.DataFrame:
    cos = np.cos(np.radians(60))
    xy = lambda lat, lon: np.column_stack([lon * cos * 111.32, lat * 111.32])
    sit = sit.reset_index(drop=True)
    stops = df[["stop", "stop_lat", "stop_lon"]].dropna().drop_duplicates("stop").reset_index(drop=True)
    tree = cKDTree(xy(sit["lat"].values, sit["lon"].values))
    near = tree.query_ball_point(xy(stops["stop_lat"].values, stops["stop_lon"].values), r=1.0)
    counts = [len(x) for x in near]
    pairs = pd.DataFrame({"stop": np.repeat(stops["stop"].values, counts),
                          "k": np.concatenate([np.asarray(x, dtype=int) for x in near]) if sum(counts) else np.array([], int),
                          "stop_lat": np.repeat(stops["stop_lat"].values, counts), "stop_lon": np.repeat(stops["stop_lon"].values, counts)})
    pairs = pairs.join(sit[["kind", "lanes", "t0", "t1", "seen", "lat", "lon"]], on="k")
    pairs["dist_km"] = np.hypot((pairs["lon"] - pairs["stop_lon"]) * cos * 111.32, (pairs["lat"] - pairs["stop_lat"]) * 111.32)
    con = duckdb.connect()
    con.register("r", df[["stop", "t_pred"]].reset_index(names="row"))
    con.register("p", pairs[["stop", "k", "kind", "lanes", "t0", "t1", "seen", "dist_km"]])
    live = "p.t0 <= r.t_pred AND r.t_pred <= p.t1 AND p.seen <= r.t_pred"
    near500 = con.execute(f"""
        SELECT r.row, count(*) AS sit_n500, max(p.lanes) AS sit_lanes500,
               sum(CASE WHEN p.kind LIKE '%Works%' OR p.kind LIKE '%Maintenance%' THEN 1 ELSE 0 END) AS sit_works500
        FROM r JOIN p ON r.stop = p.stop AND {live} AND p.dist_km <= 0.5 GROUP BY r.row""").df().set_index("row")
    sr = con.execute(f"""
        SELECT r.row, count(*) AS sit_speed_reroute1k FROM r JOIN p ON r.stop = p.stop AND {live}
        AND (p.kind LIKE '%SpeedManagement%' OR p.kind LIKE '%Rerouting%') GROUP BY r.row""").df().set_index("row")
    return pd.DataFrame(index=df.index).join(near500).join(sr).fillna(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/disruptions")
    ap.add_argument("--holdout-from", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    hold_days = [d for d in days if d >= args.holdout_from] if args.holdout_from else days[-5:]
    train_days = [d for d in days if d not in hold_days]
    alerts = alerts_table(days, Path(args.data) / "alerts.parquet")
    sit = situations_table(days, Path(args.data) / "situations.parquet")
    print(f"alerts {len(alerts)} rows ({alerts['entity_id'].nunique()} alerts); situations {len(sit)} records, "
          f"types {sit['kind'].value_counts().head(5).to_dict()}", flush=True)
    df = train.load(args.data, [(train_days, 4_000_000), (hold_days, 5_000_000)])
    df = add_clock(df[df["exp_delay"].notna()].reset_index(drop=True))
    df = df.join(alert_features(df, alerts)).join(situation_features(df, sit))
    print("flag shares:", {c: round(float((df[c] > 0).mean()), 4) for c in GROUPS["alerts"] + GROUPS["situations"]}, flush=True)
    train.GROUPS.update(GROUPS)
    hold = df[df["local_date"].isin(hold_days)].reset_index(drop=True)
    rest = df[~df["local_date"].isin(hold_days)].reset_index(drop=True)
    embargo = int(min(3 * 3600, 0.05 * (rest["aimed"].max() - rest["aimed"].min())))
    tr, va, _, _ = split_by_time(rest, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
    base = ["siri", "calendar", "network", "clock"]
    preds = {}
    for name, extra in [("A clock", []), ("B +alerts", ["alerts"]), ("C +situations", ["situations"]), ("D +both", ["alerts", "situations"])]:
        _, preds[name], _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, base + extra)
        print(name, "done", flush=True)
    err_a = hold["target"].values - preds["A clock"]
    flags = {"all rows": np.ones(len(hold), bool)}
    for c in GROUPS["alerts"]:
        flags[f"{c} = 1"] = (hold[c] > 0).values
    flags["sit_n500 >= 1 (a situation within 500 m)"] = (hold["sit_n500"] > 0).values
    flags["sit_works500 >= 1 (roadworks within 500 m)"] = (hold["sit_works500"] > 0).values
    flags["sit_lanes500 >= 1 (lane restricted within 500 m)"] = (hold["sit_lanes500"] > 0).values
    flags["sit_speed_reroute1k >= 1"] = (hold["sit_speed_reroute1k"] > 0).values
    rows = []
    for label, m in flags.items():
        if m.sum() < 2000:
            rows.append({"rows": label, "n": int(m.sum())})
            continue
        sub = hold[m].reset_index(drop=True)
        row = {"rows": label, "n": int(m.sum()), "mae_A": float(np.abs(err_a[m]).mean()), "bias_A": float(err_a[m].mean()),
               "bias_A_rest": float(err_a[~m].mean()) if (~m).any() else np.nan}
        for name in ["B +alerts", "C +situations", "D +both"]:
            d = metrics.paired_bootstrap(sub, preds[name][m], preds["A clock"][m], n_boot=2000)
            row[f"{name[0]}_vs_A"], row[f"{name[0]}_lo"], row[f"{name[0]}_hi"] = d["mae_diff"], d["ci_low"], d["ci_high"]
        rows.append(row)
        print(f"{label:50s} n={m.sum():8d} MAE A {row['mae_A']:6.1f} bias A {row['bias_A']:+6.1f} (others {row['bias_A_rest']:+.1f}) | "
              + " | ".join(f"{k} {row[f'{k}_vs_A']:+.2f} [{row[f'{k}_lo']:+.2f},{row[f'{k}_hi']:+.2f}]" for k in "BCD"), flush=True)
    pd.DataFrame(rows).to_csv(out / "disruptions.csv", index=False)


if __name__ == "__main__":
    main()
