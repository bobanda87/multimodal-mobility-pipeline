"""
Road situations (roadworks, lane closures, accidents) near the stop: which radius carries the information, and is it the
place or only the time?

disruption_features.py used 500 m (and 1 km for speed management / rerouting). Here the same three features
(number of active situations, roadworks among them, most lanes restricted) are built for 300, 500 and 700 m, and each
radius is tested twice:

  S<r>  SIRI + clock + situation features within r metres
  P<r>  the same features SHUFFLED among rows of the same hour (placebo: the time and the overall rate of situations
        are kept, the place is destroyed)

Gain = MAE difference to the SIRI + clock model A (seconds, negative = better), paired bootstrap over trips, on all
holdout rows and on rows by distance of the nearest active situation (<= 300 m, 300-500 m, 500-700 m).
If S beats A and P does not, the gain comes from the place.

  PYTHONPATH=. .venv/bin/python -m prediction.situation_radius --data prediction/data --holdout-from 2026-11-28
"""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from prediction import metrics, train
from prediction.disruption_features import situations_table
from prediction.split import split_by_time
from prediction.traffic_placebo import add_clock

RADII_M = (300, 500, 700)


def situation_radius_features(df: pd.DataFrame, sit: pd.DataFrame, radii_m=RADII_M) -> pd.DataFrame:
    """For each radius: count of active situations, roadworks among them, most lanes restricted. Also the distance of the
    nearest active situation (km, NaN if none within the largest radius). Only situations seen and valid at t_pred count."""
    cos = np.cos(np.radians(60))
    xy = lambda lat, lon: np.column_stack([lon * cos * 111.32, lat * 111.32])
    sit = sit.reset_index(drop=True)
    stops = df[["stop", "stop_lat", "stop_lon"]].dropna().drop_duplicates("stop").reset_index(drop=True)
    rmax = max(radii_m) / 1000
    near = cKDTree(xy(sit["lat"].values, sit["lon"].values)).query_ball_point(xy(stops["stop_lat"].values, stops["stop_lon"].values), r=rmax)
    counts = [len(x) for x in near]
    pairs = pd.DataFrame({"stop": np.repeat(stops["stop"].values, counts),
                          "k": np.concatenate([np.asarray(x, dtype=int) for x in near]) if sum(counts) else np.array([], int),
                          "stop_lat": np.repeat(stops["stop_lat"].values, counts), "stop_lon": np.repeat(stops["stop_lon"].values, counts)})
    pairs = pairs.join(sit[["kind", "lanes", "t0", "t1", "seen", "lat", "lon"]], on="k")
    pairs["dist_km"] = np.hypot((pairs["lon"] - pairs["stop_lon"]) * cos * 111.32, (pairs["lat"] - pairs["stop_lat"]) * 111.32)
    pairs["works"] = (pairs["kind"].str.contains("Works|Maintenance", regex=True, na=False)).astype(int)
    con = duckdb.connect()
    con.register("r", df[["stop", "t_pred"]].reset_index(names="row"))
    con.register("p", pairs[["stop", "lanes", "t0", "t1", "seen", "dist_km", "works"]])
    live = "p.t0 <= r.t_pred AND r.t_pred <= p.t1 AND p.seen <= r.t_pred"
    out = pd.DataFrame(index=df.index)
    for m in radii_m:
        q = con.execute(f"""SELECT r.row, count(*) AS sit_n{m}, sum(p.works) AS sit_works{m}, max(p.lanes) AS sit_lanes{m}
                            FROM r JOIN p ON r.stop = p.stop AND {live} AND p.dist_km <= {m / 1000} GROUP BY r.row""").df().set_index("row")
        out = out.join(q)
    dmin = con.execute(f"SELECT r.row, min(p.dist_km) AS sit_dmin FROM r JOIN p ON r.stop = p.stop AND {live} GROUP BY r.row").df().set_index("row")
    return out.join(dmin).fillna({c: 0 for c in out.columns if c != "sit_dmin"})


def shuffle_within_hours(df: pd.DataFrame, cols: list[str], seed: int = 0) -> pd.DataFrame:
    """Permute the given columns among the rows of each hour of the prediction time (vectorised)."""
    out = df.copy()
    key = (out["t_pred"] // 3600).astype("int64").values
    rng = np.random.default_rng(seed)
    by_key = np.argsort(key, kind="stable")
    shuffled = np.lexsort((rng.random(len(out)), key))
    for c in cols:
        v = out[c].values
        new = v.copy()
        new[by_key] = v[shuffled]
        out[c] = new
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/situation_radius")
    ap.add_argument("--holdout-from", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    hold_days = [d for d in days if d >= args.holdout_from] if args.holdout_from else days[-5:]
    train_days = [d for d in days if d not in hold_days]
    sit = situations_table(days, Path(args.data) / "situations.parquet")
    df = train.load(args.data, [(train_days, 4_000_000), (hold_days, 5_000_000)])
    df = add_clock(df[df["exp_delay"].notna()].reset_index(drop=True))
    df = df.join(situation_radius_features(df, sit))
    groups = {f"sit{m}": [f"sit_n{m}", f"sit_works{m}", f"sit_lanes{m}"] for m in RADII_M}
    train.GROUPS["clock"] = ["minute_of_day"]
    train.GROUPS.update(groups)
    print("share of rows with a situation:", {m: round(float((df[f"sit_n{m}"] > 0).mean()), 4) for m in RADII_M}, flush=True)

    hold = df[df["local_date"].isin(hold_days)].reset_index(drop=True)
    rest = df[~df["local_date"].isin(hold_days)].reset_index(drop=True)
    embargo = int(min(3 * 3600, 0.05 * (rest["aimed"].max() - rest["aimed"].min())))
    tr, va, _, _ = split_by_time(rest, fractions=(0.85, 0.15, 0.0), embargo_s=embargo)
    base = ["siri", "calendar", "network", "clock"]
    preds = {}
    _, preds["A"], _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, base)
    print("A done", flush=True)
    for m in RADII_M:
        _, preds[f"S{m}"], _ = train.fit_predict(rest.iloc[tr], rest.iloc[va], hold, base + [f"sit{m}"])
        print(f"S{m} done", flush=True)
        cols = groups[f"sit{m}"]
        rest_s, hold_s = shuffle_within_hours(rest, cols), shuffle_within_hours(hold, cols)
        _, preds[f"P{m}"], _ = train.fit_predict(rest_s.iloc[tr], rest_s.iloc[va], hold_s, base + [f"sit{m}"])
        print(f"P{m} done", flush=True)

    d = hold["sit_dmin"]
    subsets = {"all holdout rows": np.ones(len(hold), bool), "nearest situation <= 300 m": (d <= 0.3).values,
               "nearest 300-500 m": ((d > 0.3) & (d <= 0.5)).values, "nearest 500-700 m": ((d > 0.5) & (d <= 0.7)).values}
    rows = []
    for label, mask in subsets.items():
        sub = hold[mask].reset_index(drop=True)
        row = {"rows": label, "n": int(mask.sum()), "mae_A": float(np.abs(preds["A"][mask] - sub["target"]).mean())}
        for name in [k for k in preds if k != "A"]:
            r = metrics.paired_bootstrap(sub, preds[name][mask], preds["A"][mask], n_boot=2000)
            row[f"{name}_vs_A"], row[f"{name}_lo"], row[f"{name}_hi"] = r["mae_diff"], r["ci_low"], r["ci_high"]
        rows.append(row)
        print(f"\n{label} (n={row['n']}, MAE A {row['mae_A']:.2f})")
        for name in [k for k in preds if k != "A"]:
            print(f"   {name:5s} {row[f'{name}_vs_A']:+.2f} [{row[f'{name}_lo']:+.2f}, {row[f'{name}_hi']:+.2f}]", flush=True)
    pd.DataFrame(rows).to_csv(out / "situation_radius.csv", index=False)


if __name__ == "__main__":
    main()
