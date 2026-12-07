"""
Sensitivity of the spatial autocorrelation (global Moran's I, static study) to the size of the grid cell and to the
minimum number of stops per cell.

The static study (analysis/multi_city_spatial_autocorrelation.py, frozen at tag static-study-v1) fixes the zone at a
1 km cell with at least 15 stops. Here the zoning functions of that module are reused unchanged for cells of 0.5, 1 and
2 km and thresholds of 10, 15 and 20 stops, on the same windows (W-B, W-C), the same six cities and the same two
metrics (activity = stop updates per zone, delay = mean arrival delay per zone). The 1 km / 15 stops row must give
the numbers of the published table (check printed first).

The raw SIRI-ET files (S3, stop level) are read once per operator and window and kept as sums per stop
(prediction/data/zone_stop_agg.parquet), so every zoning is a join and an aggregation.

Stop coordinates: the Entur national GTFS stops.txt (analysis/reference/_gtfs_norway_tmp.zip, feed of April 2026).

  (set -a; source .env; set +a; unset AWS_PROFILE; PYTHONPATH=. .venv/bin/python -m prediction.zone_sensitivity --out prediction/results/zone_sensitivity)
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from analysis import multi_city_spatial_autocorrelation as mc
from analysis.pt_spatial_zones import load_stop_coords

ZIP = Path("analysis/reference/_gtfs_norway_tmp.zip")
CACHE = Path("prediction/data/zone_stop_agg.parquet")
CELLS_KM = [0.5, 1.0, 2.0]
MIN_STOPS = [10, 15, 20]


def stop_coords(tmp: Path) -> pl.DataFrame:
    tmp.mkdir(parents=True, exist_ok=True)
    f = tmp / "stops.txt"
    if not f.exists():
        with zipfile.ZipFile(ZIP) as z:
            z.extract("stops.txt", tmp)
    return load_stop_coords(str(f))


def stop_aggregates() -> pl.DataFrame:
    """Per (window, city, stop): rows, rows with a delay, sum of delays."""
    if CACHE.exists():
        return pl.read_parquet(CACHE)
    parts = []
    for p in mc.WINDOWS:
        win = p["name"].split(" ")[0]
        dates = mc._dates_in_window(p["start_date"], p["end_date"])
        for city, cfg in mc.CITIES.items():
            pt = mc.load_stop_level_pt_for_operator(cfg["operator"], dates)
            print(f"{win} {city}: {pt.height} stop updates", flush=True)
            if pt.height == 0:
                continue
            parts.append(pt.group_by("stop_id").agg(
                pl.len().alias("n"), pl.col("arrival_delay").is_not_null().sum().alias("n_delay"),
                pl.col("arrival_delay").sum().alias("sum_delay")).with_columns(pl.lit(win).alias("window"), pl.lit(city).alias("city")))
    out = pl.concat(parts)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(CACHE)
    return out


def zones(coords: pl.DataFrame, agg: pl.DataFrame, win: str, city: str, cell_km: float, min_stops: int) -> pl.DataFrame | None:
    cfg = mc.CITIES[city]
    z = mc.assign_grid_zones(coords, city, cfg["lat_c"], cfg["lon_c"], cfg["dlat"], cfg["dlon"], cell_km=cell_km, min_stops=min_stops)
    if z.height == 0:
        return None
    zs = mc.zone_summary(z)
    a = agg.filter((pl.col("window") == win) & (pl.col("city") == city)).join(z.select(["stop_id", "zone_id"]).unique(), on="stop_id", how="inner")
    if a.height == 0:
        return None
    s = a.group_by("zone_id").agg(pl.col("n").sum().alias("activity"), pl.col("sum_delay").sum().alias("sd"), pl.col("n_delay").sum().alias("n_delay_obs"))
    s = s.with_columns((pl.col("sd") / pl.col("n_delay_obs")).alias("delay")).drop("sd")
    return zs.join(s, on="zone_id", how="left").sort(["cx", "cy"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="prediction/results/zone_sensitivity")
    ap.add_argument("--tmp", default="prediction/data/gtfs_tmp")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    coords = stop_coords(Path(args.tmp))
    agg = stop_aggregates()
    rows = []
    for win in ["W-B", "W-C"]:
        for city in mc.CITIES:
            for cell in CELLS_KM:
                for ms in MIN_STOPS:
                    zdf = zones(coords, agg, win, city, cell, ms)
                    for metric in ["activity", "delay"]:
                        m = mc.compute_morans(zdf, metric) if zdf is not None else None
                        rows.append({"window": win, "city": city, "metric": metric, "cell_km": cell, "min_stops": ms,
                                     "n_zones": int(zdf.height) if zdf is not None else 0,
                                     "I": m["I"] if m else np.nan, "p": m["p_sim"] if m else np.nan})
        print(win, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "zone_sensitivity.csv", index=False)

    base = res[(res.cell_km == 1.0) & (res.min_stops == 15)]
    print("\nCHECK: 1 km / 15 stops (must match table 6 of the static study)")
    print(base.pivot_table(index=["city", "metric"], columns="window", values=["n_zones", "I", "p"]).round(3).to_string())
    res["sig"] = res["p"] < 0.05
    summary = res.groupby(["metric", "cell_km", "min_stops"]).agg(
        cities_with_I=("I", "count"), mean_I=("I", "mean"), share_I_positive=("I", lambda s: float((s.dropna() > 0).mean())),
        share_significant=("sig", "mean"), mean_zones=("n_zones", "mean")).reset_index()
    summary.to_csv(out / "zone_sensitivity_summary.csv", index=False)
    print("\nSUMMARY over cities and windows")
    print(summary.round(3).to_string(index=False))
    wide = res[res.window == "W-B"].pivot_table(index=["city", "metric"], columns=["cell_km", "min_stops"], values="I")
    print("\nMORAN'S I, W-B (columns: cell km, min stops)")
    print(wide.round(2).to_string())


if __name__ == "__main__":
    main()
