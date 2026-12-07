"""
How many of the "significant" results of the link analyses survive a correction for the number of tests made?

Every analysis table holds many tests (30 weather effects by regime, 324 transfer designs, ...). With a 95% interval one
in twenty empty effects looks significant by chance. The Benjamini-Hochberg procedure controls the expected share of false
discoveries (FDR, 5%) among the results called significant.

The bootstrap gives an interval, not a p-value. Here p is approximated from the interval: standard error = (hi - lo) / 3.92,
z = estimate / standard error, two-sided normal p. It is an approximation (percentile intervals can be asymmetric): the original
bootstrap gives an interval, not a p-value. Shown next to the interval as p (approximate) and q (Benjamini-Hochberg adjusted,
per family); the conclusion rests on the effect size, the interval and the practical significance, not on q < 0.05 alone.

Tiers (declared by hypothesis, not by result; nothing was registered in advance, so even "primary" is not a pre-registered test):
  primary (H3, H4)  weather x regime, co-movement of modes, lead asymmetry   q < 0.05 = "robust finding"
  secondary         every other family                                     q < 0.10 = "exploratory signal, candidate for further checks"
  robustness        temperature and bikes windows                          no claim
Families (tests asked about the same kind of link):
  weather x regime (mode_regimes/weather_by_regime.csv)   comovement of modes by regime (mode_regimes/comovement.csv, raw)
  transfers (transfer_radius.csv)   city and station links (multimodal_links)   intercity (city_to_far, city_to_flights, flight_links)
  weather and flights (avinor correlations_new, conditions_new)   temperature and bikes (bike_temperature.csv)

  PYTHONPATH=. .venv/bin/python -m prediction.fdr_correction --final prediction/results/final_2026-12-05 --out prediction/results/final_2026-12-05/fdr
"""
import argparse
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["r", "effect"]


def approx_p(est: pd.Series, lo: pd.Series, hi: pd.Series) -> pd.Series:
    se = (hi - lo) / 3.92
    z = (est / se.where(se > 0)).abs()
    return z.apply(lambda v: np.nan if pd.isna(v) else 2 * (1 - 0.5 * (1 + erf(v / sqrt(2)))))


def bh(p: pd.Series, q: float = 0.05) -> pd.Series:
    """Benjamini-Hochberg: True for the tests that are significant at false discovery rate q."""
    ok = p.notna()
    pv = p[ok].values
    order = np.argsort(pv)
    m = len(pv)
    passed = pv[order] <= q * (np.arange(1, m + 1) / m)
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    keep = np.zeros(m, bool)
    keep[order[:k]] = True
    out = pd.Series(False, index=p.index)
    out[ok] = keep
    return out


def bh_q(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (q-values): the smallest false discovery rate at which the test is still called significant."""
    ok = p.notna()
    pv = p[ok].values
    order = np.argsort(pv)
    m = len(pv)
    q = pv[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1].clip(max=1.0)
    out = np.empty(m)
    out[order] = q
    res = pd.Series(np.nan, index=p.index)
    res[ok] = out
    return res


TIERS = {  # by hypothesis, not by result; nothing was registered before the analysis
    "weather x regime": "primary (H3)",
    "comovement of modes by regime": "primary (H4)",
    "lead asymmetry of modes": "primary (H4)",
    "temperature -> bikes (winter windows)": "robustness",
}


def label(tier: str, q: float) -> str:
    """primary: q < 0.05 'robust finding'; secondary: q < 0.10 'exploratory signal'; robustness checks make no claim."""
    if tier == "robustness":
        return "check, no claim"
    if tier.startswith("primary"):
        return "robust finding" if q <= 0.05 else ("borderline, not robust" if q <= 0.10 else "")
    return "exploratory signal" if q <= 0.10 else ""


def family(name: str, df: pd.DataFrame, label_cols: list[str]) -> tuple[dict, pd.DataFrame]:
    est = next(c for c in KEYS if c in df.columns)
    d = df.dropna(subset=[est, "lo", "hi"]).copy()
    d["p_approx"] = approx_p(d[est], d["lo"], d["hi"])
    d["ci_excludes_zero"] = (d["lo"] > 0) | (d["hi"] < 0)
    d["q_value"] = bh_q(d["p_approx"])
    d["survives_fdr"] = d["q_value"] <= 0.05
    tier = TIERS.get(name, "secondary")
    d["tier"] = tier
    d["label"] = [label(tier, q) for q in d["q_value"]]
    d["row"] = d[label_cols].astype(str).agg(" | ".join, axis=1)
    stats = {"family": name, "tier": tier, "tests": len(d), "ci_excludes_zero": int(d["ci_excludes_zero"].sum()), "survive_bh_5pct": int(d["survives_fdr"].sum()), "survive_bh_10pct": int((d["q_value"] <= 0.10).sum()),
             "expected_false_among_ci_excl_zero": round(0.05 * len(d), 1)}
    return stats, d[["row", est, "lo", "hi", "p_approx", "q_value", "ci_excludes_zero", "survives_fdr", "tier", "label"]].rename(columns={est: "estimate"}).assign(family=name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", required=True, help="folder of the final run (prediction/results/final_<last day>)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    F, out = Path(args.final), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rd = lambda f: pd.read_csv(F / f)
    com = rd("mode_regimes/comovement.csv")
    lead = rd("mode_influence/lead_asymmetry.csv")
    lead = lead[lead["design"].str.contains("main")].rename(columns={"lead_asymmetry": "r", "asym_lo": "lo", "asym_hi": "hi"})
    specs = [
        ("lead asymmetry of modes", lead, ["pair"]),
        ("weather x regime", rd("mode_regimes/weather_by_regime.csv"), ["regime", "condition", "outcome"]),
        ("comovement of modes by regime", com, ["regime", "pair", "design"]),
        ("transfers (radius x hubs x design x lag)", rd("transfer_radius/transfer_radius.csv"), ["radius_m", "hubs_of", "design", "rail_leads_bus_by_min"]),
        ("city links", rd("links/city_links.csv"), ["pair"]),
        ("station links", rd("links/station_links.csv"), ["subset", "design", "delay_leads_rentals_by_min"]),
        ("intercity", rd("intercity/city_to_far.csv"), ["city_vs", "city_leads_by_min"]),
        ("flights and access to the airport", rd("links_extra/flight_links.csv"), ["mode", "flight_measure", "pt_follows_flights_by_min"]),
        ("weather -> flights (new pipeline)", rd("avinor/correlations_new.csv"), ["x", "y", "x_leads_by_min"]),
        ("temperature -> bikes (winter windows)", rd("bike_temperature/bike_temperature.csv"), ["window", "temperature", "variant"]),
    ]
    stats, rows = [], []
    for name, df, labels in specs:
        s, d = family(name, df, labels)
        stats.append(s)
        rows.append(d)
    res = pd.DataFrame(stats)
    res.to_csv(out / "fdr_summary.csv", index=False)
    pd.concat(rows).to_csv(out / "fdr_tests.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.to_string(index=False))
    pd.set_option("display.max_colwidth", 80)
    for name in ["weather x regime"]:
        d = pd.concat(rows)
        d = d[(d["family"] == name) & d["ci_excludes_zero"]]
        print("\nSIGNIFICANT BY THE INTERVAL IN:", name)
        print(d[["row", "estimate", "lo", "hi", "p_approx", "q_value", "label"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
