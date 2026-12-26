"""
Does the delay of one mode lead the delay of another? (hypothesis H4, influence of one mode on another)

Oslo, 15-minute panel of mean delays of buses, trams, metro and trains (same panel as mode_regimes.py), hours 6-22.

  lags     Main measure, stated in advance: correlation of mode A at t and mode B at t + k, k = -2 h .. +2 h in 15-minute steps,
           hours 6-22, the level of the day kept (what the modes share on a bad day is part of the link). Direction is read only
           from the lags: "lead asymmetry" = mean r over k = +15..+60 min (A leads B) minus mean r over k = -15..-60 min (B leads
           A). Sensitivity: the mean of the day removed.
  events   Event study. An episode of mode A = at least two consecutive quarters of an hour in which the delay of A is above its
           own 95th percentile for its (day type, hour) (the mean of the same hour on the other days is the reference, because
           an episode is a deviation from the usual delay of that hour, not the rush hour itself).
           Main: delay of B in the episode, against the same hours of the other days of the same type. The jump at the start
           (episode minus the 4 quarters before it) is the estimate that counts: a common cause or the reverse direction shows up
           as B already high before the episode. Sensitivity: B against the other quarters of the same day (day level removed).
           Interval: bootstrap over days; placebo: the same episode moved to a random other day of the same type. Entur alerts
           (alerts.parquet) are counted per mode; there are too few of them for metro and rail for an event study.

  PYTHONPATH=. .venv/bin/python -m prediction.mode_influence --data prediction/data --out prediction/results/mode_influence
"""
import argparse
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd

from prediction.fdr_correction import approx_p, bh
from prediction.mode_regimes import MODES, panel

ACTIVE = np.arange(24, 88)        # quarters 06:00 .. 21:45
LAGS = list(range(-8, 9))
DIR_LAGS = [1, 2, 3, 4]
PRE, POST, GUARD = 4, 8, 4
N_BOOT, N_PERM = 5000, 2000


def matrices(g: pd.DataFrame):
    q = (g["qow"] % 96).values
    days = sorted(g["day"].unique())
    d = g["day"].map(pd.Series(range(len(days)), index=days)).values
    X = {}
    for m in MODES + ["precip"]:
        a = np.full((len(days), 96), np.nan)
        a[d, q] = g[m].values
        mask = np.ones(96, bool)
        mask[ACTIVE] = False
        a[:, mask] = np.nan
        X[m] = a
    weekend = np.array([pd.Timestamp(x).dayofweek >= 5 for x in days])
    keep = np.nansum([~np.isnan(X[m]) for m in MODES], axis=(0, 2)) >= 20
    return [x for x, k in zip(days, keep) if k], weekend[keep], {m: a[keep] for m, a in X.items()}


def rhythm_resid(x: np.ndarray, weekend: np.ndarray) -> np.ndarray:
    """x minus the mean of the same (day type, hour) over the OTHER days."""
    r = np.full_like(x, np.nan)
    h = np.arange(96) // 4
    for wk in (False, True):
        idx = np.where(weekend == wk)[0]
        ok = ~np.isnan(x[idx])
        v = np.where(ok, x[idx], 0.0)
        s_h = np.stack([v[:, h == k].sum(1) for k in range(24)], 1)
        c_h = np.stack([ok[:, h == k].sum(1) for k in range(24)], 1)
        S, C = s_h.sum(0), c_h.sum(0)
        for i, di in enumerate(idx):
            n = C - c_h[i]
            mean = np.where(n >= 8, (S - s_h[i]) / np.maximum(n, 1), np.nan)
            r[di] = x[di] - mean[h]
    return r


def day_demean(x: np.ndarray) -> np.ndarray:
    return x - np.nanmean(x, axis=1, keepdims=True)


def boot_weights(n_days: int, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_days, n_days), minlength=n_days) for _ in range(n_boot)]).astype(float)


def lag_stats(A: np.ndarray, B: np.ndarray, k: int) -> np.ndarray:
    """Per-day sufficient statistics (n, sx, sy, sxx, syy, sxy) of the pairs (A[t], B[t + k])."""
    x, y = (A[:, :96 - k], B[:, k:]) if k >= 0 else (A[:, -k:], B[:, :96 + k])
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    return np.stack([ok.sum(1), x.sum(1), y.sum(1), (x * x).sum(1), (y * y).sum(1), (x * y).sum(1)], 1).astype(float)


def r_of(s: np.ndarray) -> np.ndarray:
    n, sx, sy, sxx, syy, sxy = s.T
    den = np.sqrt(np.maximum((n * sxx - sx * sx) * (n * syy - sy * sy), 0))
    return np.where(den > 0, (n * sxy - sx * sy) / np.where(den > 0, den, 1), np.nan)


def ci(boot: np.ndarray) -> tuple[float, float]:
    return float(np.nanquantile(boot, 0.025)), float(np.nanquantile(boot, 0.975))


RUSH_Q = np.r_[28:40, 60:72]      # 07:00-09:45 and 15:00-17:45


def part_of_day(X: dict[str, np.ndarray], weekend: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """The same raw series, but only the cells of one part of the week (other cells set to missing), so that the lags and the
    lead asymmetry can be read separately for the weekday rush hours, the other weekday hours and the weekend."""
    rush = np.zeros(96, bool)
    rush[RUSH_Q] = True
    parts = {"part of day: weekday rush": (~weekend[:, None]) & rush[None, :],
             "part of day: weekday other (6-22)": (~weekend[:, None]) & ~rush[None, :],
             "part of day: weekend (6-22)": weekend[:, None] & np.ones(96, bool)[None, :]}
    return {name: {m: np.where(mask, X[m], np.nan) for m in MODES} for name, mask in parts.items()}


def lag_analysis(M: dict[str, dict[str, np.ndarray]], W: np.ndarray):
    lag_rows, asym_rows = [], []
    for design, mats in M.items():
        for a, b in combinations(MODES, 2):
            S = {k: lag_stats(mats[a], mats[b], k) for k in LAGS}
            for k in LAGS:
                r = float(r_of(S[k].sum(0, keepdims=True))[0])
                lo, hi = ci(r_of((W @ S[k]).reshape(-1, 6)))
                lag_rows.append({"design": design, "a": a, "b": b, "a_leads_b_by_min": 15 * k, "r": r, "lo": lo, "hi": hi,
                                 "n": int(S[k][:, 0].sum())})

            def comp(ks, sign):
                tot = np.mean([r_of(S[sign * kk].sum(0, keepdims=True))[0] for kk in ks])
                bt = np.mean([r_of(W @ S[sign * kk]) for kk in ks], axis=0)
                return tot, bt
            ab, ab_b = comp(DIR_LAGS, 1)
            ba, ba_b = comp(DIR_LAGS, -1)
            lo, hi = ci(ab_b - ba_b)
            r0 = float(r_of(S[0].sum(0, keepdims=True))[0])
            r0lo, r0hi = ci(r_of(W @ S[0]))
            asym_rows.append({"design": design, "pair": f"{a} - {b}", "r_lag0": r0, "r_lag0_lo": r0lo, "r_lag0_hi": r0hi,
                              "mean_r_a_leads_b_15_60min": float(ab), "mean_r_b_leads_a_15_60min": float(ba),
                              "lead_asymmetry": float(ab - ba), "asym_lo": lo, "asym_hi": hi})
    return pd.DataFrame(lag_rows), pd.DataFrame(asym_rows)


def episodes(R: np.ndarray, thr: float, min_len: int = 2) -> list[tuple[int, int, int]]:
    hit = np.nan_to_num(R, nan=-1e9) >= thr
    out = []
    for d in range(R.shape[0]):
        q = 0
        while q < 96:
            if hit[d, q]:
                e = q
                while e + 1 < 96 and hit[d, e + 1]:
                    e += 1
                if e - q + 1 >= min_len:
                    out.append((d, q, e - q + 1))
                q = e + 1
            else:
                q += 1
    return out


def control_mean(RB: np.ndarray, RA: np.ndarray, thr: float, eps) -> np.ndarray:
    """Mean of B on each day in the quarters that are not in or near an episode of A and not a high quarter of A."""
    blocked = np.nan_to_num(RA, nan=-1e9) >= thr
    for d, q, L in eps:
        blocked[d, max(q - GUARD, 0):min(q + L + GUARD, 96)] = True
    v = np.where(blocked, np.nan, RB)
    n = (~np.isnan(v)).sum(1)
    with np.errstate(all="ignore"):
        m = np.nanmean(v, axis=1)
    return np.where(n >= 20, m, np.nan)


def episode_values(eps, RB, cB):
    during, prof = [], []
    for d, q, L in eps:
        seg = RB[d, q:q + L]
        during.append(np.nanmean(seg) - cB[d] if (~np.isnan(seg)).any() else np.nan)
        row = []
        for k in range(-PRE, POST + 1):
            t = q + k
            row.append(RB[d, t] - cB[d] if 0 <= t < 96 else np.nan)
        prof.append(row)
    return np.array(during), np.array(prof)


def day_mean_effect(vals: np.ndarray, days: np.ndarray, W: np.ndarray):
    ok = ~np.isnan(vals)
    s = np.bincount(days[ok], weights=vals[ok], minlength=W.shape[1])
    n = np.bincount(days[ok], minlength=W.shape[1]).astype(float)
    est = s.sum() / n.sum() if n.sum() else np.nan
    bt = (W @ s) / np.where(W @ n > 0, W @ n, np.nan)
    return est, *ci(bt), int(n.sum())


def event_study(R, X, weekend, W, rng, day_control: bool, pct: float = 0.95):
    rows, prof_rows = [], []
    for a, b in permutations(MODES, 2):
        thr = float(np.nanquantile(R[a], pct))
        eps = episodes(R[a], thr)
        if len(eps) < 5:
            continue
        cB = control_mean(R[b], R[a], thr, eps) if day_control else np.zeros(R[b].shape[0])
        during, prof = episode_values(eps, R[b], cB)
        days = np.array([e[0] for e in eps])
        est, lo, hi, n = day_mean_effect(during, days, W)
        pre = np.nanmean(prof[:, :PRE], axis=1)
        jump = during - pre
        je, jlo, jhi, _ = day_mean_effect(jump, days, W)
        # placebo: the same time of day and length on another day of the same type, jump = episode quarters minus the 4 before
        cands = []
        for d, q, L in eps:
            c = []
            for d2 in range(R[b].shape[0]):
                if d2 == d or weekend[d2] != weekend[d] or q < PRE:
                    continue
                seg, bef = R[b][d2, q:q + L], R[b][d2, q - PRE:q]
                if (~np.isnan(seg)).any() and (~np.isnan(bef)).any():
                    c.append(np.nanmean(seg) - np.nanmean(bef))
            if c:
                cands.append(np.array(c))
        perm = np.array([np.mean([rng.choice(c) for c in cands]) for _ in range(N_PERM)])
        p = (1 + int((np.abs(perm - perm.mean()) >= abs(je - perm.mean())).sum())) / (1 + N_PERM)
        pe, plo, phi, _ = day_mean_effect(pre, days, W)
        dry = np.array([np.nanmax(np.nan_to_num(X["precip"][d, q:q + L], nan=0.0)) < 0.1 for d, q, L in eps])
        de, dlo, dhi, dn = day_mean_effect(np.where(dry, during, np.nan), days, W)
        amean = float(np.mean([np.nanmean(R[a][d, q:q + L]) for d, q, L in eps]))
        rows.append({"a_episode_in": a, "effect_on": b, "episodes": len(eps), "days_with_episodes": int(len(set(days))),
                     "threshold_a_s": thr, "a_mean_excess_during_s": amean, "effect_on_b_s": est, "lo": lo, "hi": hi,
                     "before_start_s": pe, "before_lo": plo, "before_hi": phi,
                     "jump_at_start_s": je, "jump_lo": jlo, "jump_hi": jhi, "p_placebo_jump": p,
                     "dry_episodes": dn, "dry_effect_s": de, "dry_lo": dlo, "dry_hi": dhi,
                     "b_mean_s": float(np.nanmean(X[b]))})
        for j, k in enumerate(range(-PRE, POST + 1)):
            e, l, h, _ = day_mean_effect(prof[:, j], days, W)
            prof_rows.append({"a_episode_in": a, "effect_on": b, "k_quarters_from_start": k, "effect_s": e, "lo": l, "hi": h})
    ev = pd.DataFrame(rows)
    ev["jump_survives_fdr"] = bh(ev["p_placebo_jump"])
    return ev, pd.DataFrame(prof_rows)


def alert_counts(data: str, g: pd.DataFrame) -> pd.DataFrame:
    import duckdb
    from prediction.multimodal_links import BBOX
    lm = duckdb.sql(f"""SELECT line_ref, mode, count(*) n FROM read_parquet('{data}/features_*.parquet')
                        WHERE horizon_s = 300 AND {BBOX} AND mode IN ('bus','tram','metro','rail') GROUP BY 1, 2""").df()
    lm = lm.sort_values("n").drop_duplicates("line_ref", keep="last").set_index("line_ref")["mode"]
    a = pd.read_parquet(Path(data) / "alerts.parquet")
    a = a[a["route_id"].notna()].drop_duplicates(["entity_id", "route_id"]).assign(mode=lambda x: x["route_id"].map(lm))
    a = a[a["mode"].notna()]
    a["start"] = a[["st", "first_seen"]].max(axis=1)
    a["hours"] = (a["en"].clip(upper=a["start"] + 7 * 86400) - a["start"]) / 3600
    return a.groupby("mode").agg(alerts=("entity_id", "nunique"), median_hours=("hours", "median"),
                                 alerts_30min_to_6h=("hours", lambda h: int(((h >= 0.5) & (h <= 6)).sum()))).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="prediction/data")
    ap.add_argument("--out", default="prediction/results/mode_influence")
    ap.add_argument("--episode-pct", type=float, default=0.95,
                    help="an episode of A: at least two quarters above this percentile of A's excess delay (0.90 = milder, more episodes)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(f.stem.removeprefix("features_") for f in Path(args.data).glob("features_*.parquet"))
    g = panel(args.data, days)
    dlist, weekend, X = matrices(g)
    R = {m: rhythm_resid(X[m], weekend) for m in MODES}
    W = boot_weights(len(dlist))
    print(f"{len(dlist)} days, quarters with data: { {m: int(np.sum(~np.isnan(X[m]))) for m in MODES} }", flush=True)

    M = {"raw, day level kept (main)": {m: X[m] for m in MODES},
         "inside the day (sensitivity)": {m: day_demean(X[m]) for m in MODES}}
    M.update(part_of_day(X, weekend))
    # a different test, not the main design: each series minus the mean of the same (day type, hour) on the other days
    M["daily rhythm removed (check)"] = R
    M.update({f"daily rhythm removed (check), {k.removeprefix('part of day: ')}": v for k, v in part_of_day(R, weekend).items()})
    lags, asym = lag_analysis(M, W)
    m = asym["design"] == "raw, day level kept (main)"
    asym["survives_fdr"] = False
    asym.loc[m, "survives_fdr"] = bh(approx_p(asym.loc[m, "lead_asymmetry"], asym.loc[m, "asym_lo"], asym.loc[m, "asym_hi"]))
    lags.to_csv(out / "lags.csv", index=False)
    asym.to_csv(out / "lead_asymmetry.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nLAG 0 AND LEAD ASYMMETRY (A leads B minus B leads A, mean r over 15..60 min)")
    print(asym.round(3).to_string(index=False), flush=True)

    ev, prof = event_study(R, X, weekend, W, np.random.default_rng(0), day_control=False, pct=args.episode_pct)
    ev.to_csv(out / "events.csv", index=False)
    prof.to_csv(out / "event_profile.csv", index=False)
    print("\nEVENT STUDY (main): delay of B (s) during the episodes of A, against the same hours of the other days of the same type")
    print(ev.round(3).to_string(index=False))
    ev2, prof2 = event_study(R, X, weekend, W, np.random.default_rng(0), day_control=True, pct=args.episode_pct)
    ev2.to_csv(out / "events_same_day_control.csv", index=False)
    prof2.to_csv(out / "event_profile_same_day_control.csv", index=False)
    print("\nEVENT STUDY (sensitivity): against the other quarters of the same day")
    print(ev2.round(3).to_string(index=False))
    ac = alert_counts(args.data, g)
    ac.to_csv(out / "alerts_per_mode.csv", index=False)
    print("\nEntur alerts that name a line, per mode:")
    print(ac.to_string(index=False))


if __name__ == "__main__":
    main()
