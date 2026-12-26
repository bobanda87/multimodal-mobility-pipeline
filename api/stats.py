"""Correlation and peak / off-peak ratio over indicator series (pure functions)."""
import math
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from .cities import PEAK_HOURS

OSLO = ZoneInfo("Europe/Oslo")


def pearson(x, y) -> dict:
    """r, n, 95 % interval and two-sided p from the Fisher z transform (assumes independent observations)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 4 or x.std() == 0 or y.std() == 0:
        return {"r": None, "n": n, "ci95": None, "p": None}
    r = float(np.corrcoef(x, y)[0, 1])
    r_c = min(max(r, -0.999999), 0.999999)
    z, se = math.atanh(r_c), 1 / math.sqrt(n - 3)
    p = math.erfc(abs(z) / se / math.sqrt(2))
    return {"r": r, "n": n, "ci95": [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)], "p": p}


def is_peak(ts: datetime) -> bool:
    local = ts.astimezone(OSLO)
    return local.isoweekday() <= 5 and local.hour in PEAK_HOURS


def peak_ratio(points: list[tuple[datetime, float]]) -> dict:
    """Mean in the peak (Mon-Fri 07-10 and 15-18 local) over the mean in the rest; points are (bucket start, value)."""
    peak = [v for t, v in points if v is not None and is_peak(t)]
    off = [v for t, v in points if v is not None and not is_peak(t)]
    mp = float(np.mean(peak)) if peak else None
    mo = float(np.mean(off)) if off else None
    return {"mean_peak": mp, "mean_offpeak": mo, "n_peak": len(peak), "n_offpeak": len(off),
            "ratio": mp / mo if mp is not None and mo not in (None, 0) else None}
