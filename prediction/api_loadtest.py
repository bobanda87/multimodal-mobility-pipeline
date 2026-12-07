"""
Basic load test of the service layer (FastAPI on Lambda, DuckDB over Parquet on S3).

Steps of increasing concurrency; in each step N client threads send requests back to back (closed loop) for a fixed
time, drawing from a mix of endpoints. Per step and endpoint: p50 / p95 / p99 response time, share of failed requests
(non-2xx or timeout), throughput. A cold start is measured separately: one request after the function has been idle.

The Lambda concurrency limit of the account is shared with the collectors, so the test stops at the first step with
throttling (HTTP 429/5xx above --stop-error-share) and never goes above --max-clients.

Credentials: PHD_API_KEY in .env (never printed). URL: --url or the ApiUrl output of the phd-api stack.

  PYTHONPATH=. .venv/bin/python -m prediction.api_loadtest --url <ApiUrl> --out prediction/results/loadtest
"""
import argparse
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TIMEOUT_S = 30  # client timeout; set with --timeout (keep it above the Lambda timeout)


def endpoints() -> dict[str, tuple[str, dict]]:
    """Light and heavy queries; windows end one hour ago so that the compacted files exist."""
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S")
    day = {"start": iso(now - timedelta(hours=24)), "end": iso(now), "bucket": "hour"}
    return {
        "health": ("/health", {}),
        "sources": ("/sources", {}),
        "siri_latest_15min": ("/siri/journeys/latest", {"minutes": 15, "limit": 500}),
        "transit_delays_24h": ("/transit/delays", day),
        "weather_24h": ("/weather/observations", day),
        "bikes_24h": ("/bikes/availability", day),
        "flights_24h": ("/flights/delays", {**day, "bucket": "day"}),
        "siri_delays_6h": ("/siri/delays", {"start": iso(now - timedelta(hours=6)), "end": iso(now), "bucket": "hour"}),
    }


def heavy_probe(end_iso: str, hours: int) -> tuple[str, dict]:
    """Longer windows of /siri/delays (the API allows 72 h); measured alone, not in the mix."""
    end = datetime.fromisoformat(end_iso)
    return "/siri/delays", {"start": (end - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%S"), "end": end_iso, "bucket": "hour"}


LAST_ERROR = threading.local()  # type of the last client-side failure in this thread (status 0)


def call(base: str, key: str, path: str, params: dict) -> tuple[float, int]:
    t0 = time.perf_counter()
    LAST_ERROR.value = ""
    try:
        r = requests.get(base + path, params=params, headers={"X-API-Key": key}, timeout=TIMEOUT_S)
        code = r.status_code
    except requests.RequestException as e:
        code = 0  # timeout / connection error without an HTTP response
        LAST_ERROR.value = f"{type(e).__name__}: {str(e)[:150]}"
    return time.perf_counter() - t0, code


def run_step(base: str, key: str, eps: dict, clients: int, seconds: int, warmup: int) -> pd.DataFrame:
    rows, lock = [], threading.Lock()
    t_start = time.perf_counter()
    t_measure = t_start + warmup
    t_end = t_measure + seconds

    def worker(seed: int) -> None:
        rng = random.Random(seed)
        names = list(eps)
        while time.perf_counter() < t_end:
            name = rng.choice(names)
            dt, code = call(base, key, *eps[name])
            if time.perf_counter() >= t_measure:
                with lock:
                    rows.append({"clients": clients, "endpoint": name, "seconds": dt, "status": code, "error": LAST_ERROR.value})

    with ThreadPoolExecutor(clients) as ex:
        list(ex.map(worker, range(clients)))
    return pd.DataFrame(rows)


def summarise(d: pd.DataFrame, seconds: int) -> pd.DataFrame:
    def f(g: pd.DataFrame) -> pd.Series:
        ok = g["status"].between(200, 299)
        s = g.loc[ok, "seconds"]
        return pd.Series({"requests": len(g), "rps": len(g) / seconds, "failed_share": 1 - ok.mean(),
                          "p50_s": s.quantile(.5) if len(s) else np.nan, "p95_s": s.quantile(.95) if len(s) else np.nan,
                          "p99_s": s.quantile(.99) if len(s) else np.nan, "max_s": s.max() if len(s) else np.nan})
    return d.groupby("clients").apply(f, include_groups=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="ApiUrl of the phd-api stack")
    ap.add_argument("--out", default="prediction/results/loadtest")
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 5, 10, 20, 50])
    ap.add_argument("--max-clients", type=int, default=50)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--stop-error-share", type=float, default=0.05)
    ap.add_argument("--timeout", type=int, default=30, help="client timeout in seconds (must exceed the Lambda timeout)")
    ap.add_argument("--probe-only", action="store_true", help="only time /siri/delays windows (--probe-hours, --probe-repeats), no load steps")
    ap.add_argument("--probe-hours", type=int, nargs="+", default=[6, 12, 24, 48, 72])
    ap.add_argument("--probe-repeats", type=int, default=1)
    ap.add_argument("--cold-wait-min", type=int, default=0, help="idle minutes before the cold start probe (0 = skip; ~15 min makes a real cold start)")
    args = ap.parse_args()
    try:  # key from .env, read at run time only
        from dotenv import dotenv_values
        key = dotenv_values(".env").get("PHD_API_KEY") or os.environ.get("PHD_API_KEY", "")
    except ImportError:
        key = os.environ.get("PHD_API_KEY", "")
    if not key:
        raise SystemExit("PHD_API_KEY missing (.env or environment)")
    global TIMEOUT_S
    TIMEOUT_S = args.timeout
    base = args.url.rstrip("/")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = endpoints()

    cold = []
    if args.cold_wait_min:
        print(f"idle {args.cold_wait_min} min for a cold start probe ...", flush=True)
        time.sleep(args.cold_wait_min * 60)
        for name in ["health", "transit_delays_24h"]:
            dt, code = call(base, key, *eps[name])
            cold.append({"endpoint": name, "first_request_s": dt, "status": code})
            dt2, code2 = call(base, key, *eps[name])
            cold[-1].update({"second_request_s": dt2, "second_status": code2})
        pd.DataFrame(cold).to_csv(out / "cold_start.csv", index=False)
        print(pd.DataFrame(cold).round(2).to_string(index=False), flush=True)

    print("single request per endpoint (sanity check, also warms the function):", flush=True)
    for name, (p, q) in eps.items():
        dt, code = call(base, key, p, q)
        print(f"  {name:20s} {code} {dt:6.2f} s", flush=True)
        if code != 200:
            raise SystemExit(f"{name} returned {code}: fix the request before the load test")
    probe = []
    for h in args.probe_hours:  # single requests, one at a time: how long does the heaviest endpoint take per window?
        for rep in range(args.probe_repeats):
            dt, code = call(base, key, *heavy_probe(eps["siri_delays_6h"][1]["end"], h))
            probe.append({"endpoint": "siri_delays", "window_hours": h, "repeat": rep, "seconds": dt, "status": code})
            print(f"  siri_delays {h} h #{rep}   {code} {dt:6.2f} s", flush=True)
    pd.DataFrame(probe).to_csv(out / "siri_delays_window.csv", index=False)
    if args.probe_only:
        return

    parts = []
    for n in args.clients:
        if n > args.max_clients:
            break
        print(f"\n{n} clients, {args.warmup} s warm-up + {args.seconds} s", flush=True)
        d = run_step(base, key, eps, n, args.seconds, args.warmup)
        parts.append(d)
        s = summarise(d, args.seconds).iloc[0]
        print(f"  requests {int(s['requests'])}, {s['rps']:.1f}/s, failed {s['failed_share']:.1%}, "
              f"p50 {s['p50_s']:.2f} s, p95 {s['p95_s']:.2f} s, p99 {s['p99_s']:.2f} s", flush=True)
        if s["failed_share"] > args.stop_error_share:
            print(f"  failures above {args.stop_error_share:.0%}: stopping (do not starve the collectors of concurrency)", flush=True)
            break
        time.sleep(20)  # let the Lambda containers settle between steps
    allr = pd.concat(parts)
    allr.to_csv(out / "requests.csv", index=False)
    summarise(allr, args.seconds).to_csv(out / "by_clients.csv")
    by_ep = allr.groupby(["clients", "endpoint"]).apply(lambda g: pd.Series({
        "requests": len(g), "failed_share": 1 - g["status"].between(200, 299).mean(),
        "p50_s": g["seconds"].quantile(.5), "p95_s": g["seconds"].quantile(.95)}), include_groups=False)
    by_ep.to_csv(out / "by_clients_endpoint.csv")
    print("\nBY NUMBER OF CLIENTS\n", summarise(allr, args.seconds).round(3).to_string())
    print("\nBY ENDPOINT\n", by_ep.round(3).to_string())
    (out / "run_info.txt").write_text(f"started_utc={datetime.now(timezone.utc).isoformat()}\nsteps={args.clients}\nseconds={args.seconds}\n"
                                      f"client=laptop, threads, requests library\n")


if __name__ == "__main__":
    main()
