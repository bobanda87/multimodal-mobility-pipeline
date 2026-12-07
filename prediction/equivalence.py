"""
Is a link negligible, not only "not shown"? Equivalence test against the smallest effect size of interest (SESOI).

A result whose interval contains zero says only that the link is not shown; it can be large and imprecise (r = 0.34 [-0.13; 0.58])
or small and precise (r = 0.008 [0.002; 0.015]). Here the 90% interval of every result is compared with a band +-SESOI that was
chosen before looking at the result:

  equivalent               the whole 90% interval is inside +-SESOI: smaller than the smallest effect worth caring about
  practically significant  the whole 95% interval is beyond SESOI on one side
  detected, size open      the 95% interval excludes zero but reaches inside the band (direction shown, size not)
  inconclusive             the 95% interval contains zero and the link is not shown to be negligible

SESOI (correlations): |r| = 0.1 (the lower edge of a small effect, Cohen 1988) and, as a stricter band, 0.05.
SESOI (effects): delay of public transport 15 s (city mean per 15 minutes; 60 s is what a passenger notices and is only reported in
the text), flight delay 2 min, share of late departures 10 percentage points, bike rentals 5 per 15 minutes (whole city).
One threshold per outcome and level of aggregation; it is applied to the interval, not to the point estimate.
The test is the two one-sided tests (TOST) at 5%: the result is equivalent to zero only if the whole 90% interval (5th to 95th
percentile of 5,000 bootstrap resamples of whole days) is inside +-SESOI. The 95% intervals shown elsewhere are not used here.

  PYTHONPATH=. .venv/bin/python -m prediction.equivalence --final prediction/results/final_2026-12-05 --out prediction/results/final_2026-12-05/equivalence
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

R_BANDS = [0.1, 0.05]
TRANSPORT_SESOI_S = 15.0   # city mean delay per 15 minutes; not smaller than the resolution of the delay measurement
PASSENGER_S = 60.0          # what a passenger notices: reported next to the result, not a gate
RENTALS_SESOI = 5.0         # city bike rentals per 15 minutes (about 20 an hour in the whole city)


def verdict(lo90: float, hi90: float, lo95: float, hi95: float, s: float) -> str:
    """Four outcomes instead of yes/no (Lakens):
    equivalent                  the whole 90% interval is inside +-SESOI (TOST at 5%)
    practically significant     the whole 95% interval is beyond SESOI on one side
    detected, size open         the 95% interval excludes zero but reaches inside the band: the direction is shown, not that it is >= SESOI
    inconclusive                the 95% interval contains zero and the link is not shown to be negligible
    """
    if lo90 > -s and hi90 < s:
        return "equivalent"
    if lo95 >= s or hi95 <= -s:
        return "practically significant"
    if lo95 > 0 or hi95 < 0:
        return "detected, size open"
    return "inconclusive"


def collect(F: Path) -> pd.DataFrame:
    rd = lambda f: pd.read_csv(F / f)
    corr = [
        ("comovement of modes (raw)", rd("mode_regimes/comovement.csv"), ["regime", "pair"]),
        ("transfers: local difference", rd("transfer_radius/transfer_radius.csv").query("design == 'local difference'"), ["radius_m", "hubs_of", "rail_leads_bus_by_min"]),
        ("transfers: raw", rd("transfer_radius/transfer_radius.csv").query("design == 'raw'"), ["radius_m", "hubs_of", "rail_leads_bus_by_min"]),
        ("city links (raw)", rd("links/city_links.csv"), ["pair"]),
        ("station links: local difference", rd("links/station_links.csv").query("design == 'local difference'"), ["subset", "delay_leads_rentals_by_min"]),
        ("station links: within station", rd("links/station_links.csv").query("design == 'within station'"), ["subset", "delay_leads_rentals_by_min"]),
        ("intercity", rd("intercity/city_to_far.csv"), ["city_vs", "city_leads_by_min"]),
        ("city -> flights", rd("intercity/city_to_flights.csv"), ["city_leads_by_min"]),
        ("flights -> access to airport", rd("links_extra/flight_links.csv"), ["mode", "flight_measure", "pt_follows_flights_by_min"]),
        ("weather -> flights (new)", rd("avinor/correlations_new.csv"), ["x", "y", "x_leads_by_min"]),
        ("weather -> flights (winter)", rd("avinor/correlations_winter.csv"), ["x", "y", "x_leads_by_min"]),
        ("temperature -> bikes (winter windows)", rd("bike_temperature/bike_temperature.csv"), ["window", "temperature", "variant"]),
    ]
    rows = []
    for fam, df, labels in corr:
        d = df.dropna(subset=["r", "lo90", "hi90"])
        for _, r in d.iterrows():
            row = " | ".join(str(r[c]) for c in labels)
            rows.append({"family": fam, "kind": "r", "row": row, "estimate": r["r"], "lo": r["lo90"], "hi": r["hi90"], "lo95": r["lo"], "hi95": r["hi"], "sesoi_main": 0.1, "sesoi_strict": 0.05})

    def eff(fam, df, labels, outcome_col, est_col, sesoi):
        for _, r in df.dropna(subset=[est_col, "lo90", "hi90"]).iterrows():
            s = sesoi(r)
            if s is None:
                continue
            rows.append({"family": fam, "kind": "effect", "row": " | ".join(str(r[c]) for c in labels), "estimate": r[est_col], "lo": r["lo90"], "hi": r["hi90"], "lo95": r["lo"], "hi95": r["hi"],
                         "sesoi_main": s, "sesoi_strict": s / 2})
    eff("weather x regime", rd("mode_regimes/weather_by_regime.csv"), ["regime", "condition", "outcome"], "outcome", "effect",
        lambda r: RENTALS_SESOI if r["outcome"] == "rentals" else TRANSPORT_SESOI_S)
    for per in ["new", "winter"]:
        c = rd(f"avinor/conditions_{per}.csv")
        eff(f"flights and weather conditions ({per})", c, ["condition", "outcome"], "outcome", "effect",
            lambda r: 2.0 if r["outcome"] == "flight_delay" else (0.10 if r["outcome"] == "late_share" else TRANSPORT_SESOI_S))
    w = rd("winter/condition_effects.csv")
    eff("winter minute series (old data)", w, ["condition", "outcome"], "outcome", "effect_vs_reference",
        lambda r: TRANSPORT_SESOI_S if r["outcome"] == "mean_delay_sec" else None)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = collect(Path(args.final))
    t = t.rename(columns={"lo": "lo90", "hi": "hi90"})
    t["band_main"] = [verdict(a, b, c, d, s) for a, b, c, d, s in zip(t["lo90"], t["hi90"], t["lo95"], t["hi95"], t["sesoi_main"])]
    t["band_strict"] = [verdict(a, b, c, d, s) for a, b, c, d, s in zip(t["lo90"], t["hi90"], t["lo95"], t["hi95"], t["sesoi_strict"])]
    t["ci95_excludes_zero"] = (t["lo95"] > 0) | (t["hi95"] < 0)
    t.to_csv(out / "equivalence_tests.csv", index=False)
    summ = []
    for (fam, kind), g in t.groupby(["family", "kind"], sort=False):
        summ.append({"family": fam, "kind": kind, "tests": len(g),
                     "equivalent": int((g["band_main"] == "equivalent").sum()),
                     "practically_significant": int((g["band_main"] == "practically significant").sum()),
                     "detected_size_open": int((g["band_main"] == "detected, size open").sum()),
                     "inconclusive": int((g["band_main"] == "inconclusive").sum()),
                     "equivalent_strict": int((g["band_strict"] == "equivalent").sum()),
                     "significant_but_equivalent": int(((g["band_main"] == "equivalent") & g["ci95_excludes_zero"]).sum())})
    s = pd.DataFrame(summ)
    s.to_csv(out / "equivalence_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
