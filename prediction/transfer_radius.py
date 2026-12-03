"""
Does a late metro / tram / train make the buses next to it late? Same test as mode_links_extra.transfers, repeated for
hub radii of 100, 300 and 500 m, and with three designs of increasing strictness:

  raw               no adjustment: shows how much of the link is only the shared daily rhythm (rush hour late everywhere)
  within hub        the mean of each hub and (weekday, hour) removed: what is special to the time, per hub
  local difference  the city-wide value of each 15 minutes removed as well: what is special to THIS hub right now

Lag > 0: the rail-bound vehicle's delay is read that many minutes BEFORE the buses'. Correlation with day-block bootstrap.

  PYTHONPATH=. .venv/bin/python -m prediction.transfer_radius --data prediction/data --out prediction/results/transfer_radius
"""
import argparse
from pathlib import Path

import pandas as pd

from prediction import mode_links_extra as mle
from prediction.multimodal_links import corr_ci, demean


def links(p: pd.DataFrame, radius_m: int) -> pd.DataFrame:
    out = []
    for kind in ["all", "metro", "tram", "rail"]:
        q = (p if kind == "all" else p[p["hub_kind"] == kind]).reset_index(drop=True)
        if len(q) < 1000:
            continue
        within = demean(q, ["src", "dst"], ["hub", "how"])
        local = demean(within, ["src", "dst"], ["bin"])
        for design, d in [("raw", q), ("within hub", within), ("local difference", local)]:
            for lag in range(-4, 5):
                s = d.assign(bin=d["bin"] + lag)[["hub", "bin", "src"]]
                m = d[["hub", "bin", "dst", "day"]].merge(s, on=["hub", "bin"])
                out.append({"radius_m": radius_m, "hubs_of": kind, "design": design, "hubs": int(q["hub"].nunique()),
                            "rail_leads_bus_by_min": lag * 15, **corr_ci(m["src"].values, m["dst"].values, m["day"].values, n_boot=150)})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/transfer_radius")
    ap.add_argument("--radii-m", type=int, nargs="+", default=[100, 300, 500])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_ = []
    for r in args.radii_m:
        mle.HUB_RADIUS_KM = r / 1000
        res = links(mle.transfers(args.data), r)
        all_.append(res)
        print(f"\nRADIUS {r} m (lag 0 and the best |lag| of each design, all hubs)")
        a = res[res["hubs_of"] == "all"]
        print(a[a["rail_leads_bus_by_min"].isin([0, 15, -15, 30])].round(3).to_string(index=False), flush=True)
    pd.concat(all_).to_csv(out / "transfer_radius.csv", index=False)


if __name__ == "__main__":
    main()
