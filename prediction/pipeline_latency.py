"""
How near to real time is the pipeline? Delay from an event at the source to its availability through the API (hypothesis H1).

The chain has three segments, each measured on its own, all in seconds:

  1 source -> raw file   age of the newest information in a raw file at the moment the collector stored it
                         (collector fetch time minus the time the source gives, and S3 write time minus fetch time).
                         Read from files of one past day, a sample of the files of each source.
  2 raw -> normalized    S3 write time of the next normalized per-run file of the same family minus the S3 write time of the raw
                         file. Per-run normalized files are merged hourly and the originals deleted, so this is measured on the
                         current UTC hour only (run it any time; late in the hour gives more).
  3 API                  live: the API is polled every 15 s. SIRI (raw layer): newest fetched_at in /siri/journeys/latest, its age and
                         the lag until it first appears. Bikes (normalized layer): the API only buckets by hour, so the lag is
                         measured from the S3 write time of a normalized file to the poll in which the observation count of the
                         API grows. The 15 s poll step is the resolution.

Entur SIRI is read by the API directly from the raw layer (no normalization), the other sources through the normalized layer.
Avinor gives no publication time, so only its write and normalization delay is measured.

  PYTHONPATH=. .venv/bin/python -m prediction.pipeline_latency --day 2026-12-05 --out prediction/results/final_2026-12-05/pipeline_latency
"""
import argparse
import io
import json
import re
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import boto3
import numpy as np
import pandas as pd

BUCKET = "phdprojectdata"
PARQUET = "data/parquet"
OSLO = ZoneInfo("Europe/Oslo")
s3 = boto3.client("s3")


def ls(prefix: str) -> list[dict]:
    out, kw = [], {"Bucket": BUCKET, "Prefix": prefix}
    while True:
        r = s3.list_objects_v2(**kw)
        out += r.get("Contents", [])
        if not r.get("IsTruncated"):
            return out
        kw["ContinuationToken"] = r["NextContinuationToken"]


def read(key: str) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()))


def utc(x) -> pd.Series:
    return pd.to_datetime(x, utc=True, errors="coerce")


def secs(a, b):
    """a - b in seconds, a and b timestamps (scalar or Series)."""
    return (a - b).total_seconds() if hasattr(a, "total_seconds") or isinstance(a, pd.Timestamp) else (a - b).dt.total_seconds()


def stats(name: str, segment: str, values) -> dict:
    v = pd.Series(values, dtype=float).dropna()
    if v.empty:
        return {"source": name, "segment": segment, "n": 0}
    return {"source": name, "segment": segment, "n": int(len(v)), "median_s": float(v.median()), "p95_s": float(v.quantile(0.95)),
            "max_s": float(v.max()), "min_s": float(v.min())}


# ---------------------------------------------------------------------------------------------------- segment 1
def segment1(day: str, per_source: int) -> list[dict]:
    rows = []
    specs = [
        ("bysykkel station status", "oslobysykkel", "station_status_"),
        ("entur siri journeys", "entur_siri_national", "journeys_0"),
        ("entur vehicle positions", "entur_national", "vehicle-positions_"),
        ("vegvesen weather", "vegvesen", "weather_data_"),
        ("vegvesen travel times", "vegvesen", "travel_times_"),
        ("vegvesen situations", "vegvesen", "traffic_situations_"),
        ("avinor OSL", "avinor", "OSL_"),
    ]
    for name, folder, prefix in specs:
        files = [o for o in ls(f"{PARQUET}/{folder}/{day}/{prefix}") if name == "entur siri journeys" or not o["Key"].endswith("c.parquet")]
        step = max(len(files) // per_source, 1)
        write, age = [], []
        for o in files[::step]:
            df = read(o["Key"])
            mod = pd.Timestamp(o["LastModified"]).tz_convert("UTC")
            m = re.search(r"_(\d{2})(\d{2})(\d{2})\.parquet$", o["Key"])
            if m:  # the collectors name a file with the Oslo clock time of the save
                named = datetime.strptime(day, "%Y-%m-%d").replace(hour=int(m.group(1)), minute=int(m.group(2)), second=int(m.group(3)), tzinfo=OSLO)
                write.append((mod - pd.Timestamp(named)).total_seconds())
            if name == "bysykkel station status":
                age.append((mod - pd.to_datetime(df["last_updated"].iloc[0], unit="s", utc=True)).total_seconds())
            elif name == "entur siri journeys":
                d = df[~df["full_snapshot"]] if "full_snapshot" in df else df
                age += list((pd.to_datetime(d["fetched_at"], unit="s", utc=True) - pd.to_datetime(d["recorded_at"], unit="s", utc=True)).dt.total_seconds())
            elif name == "entur vehicle positions":
                f = pd.to_datetime(df["fetched_at"], unit="s", utc=True)
                age.append((f.iloc[0] - pd.to_datetime(df["feed_timestamp"].iloc[0], unit="s", utc=True)).total_seconds())
            elif name == "vegvesen weather":
                col = [c for c in df.columns if c.endswith("measurementTimeDefault.ns10:timeValue")]
                if col:
                    age.append((mod - utc(df[col[0]]).max()).total_seconds())
            elif name in ("vegvesen travel times", "vegvesen situations"):
                col = [c for c in df.columns if c.endswith("publicationTime")]
                if col:
                    age.append((mod - utc(df[col[0]]).max()).total_seconds())
        rows.append(stats(name, "1a file name time -> S3 write", write))
        if age:
            label = {"bysykkel station status": "1b feed timestamp -> S3 write", "entur siri journeys": "1b recorded_at -> fetched_at (changed journeys)",
                     "entur vehicle positions": "1b feed timestamp -> fetched_at"}.get(name, "1b newest measurement/publication -> S3 write")
            rows.append(stats(name, label, age))
        print(name, "files sampled", len(files[::step]), flush=True)
    return rows


# ---------------------------------------------------------------------------------------------------- segment 2
def segment2() -> list[dict]:
    now = datetime.now(timezone.utc)
    day = now.astimezone(OSLO).strftime("%Y-%m-%d")
    norm = [o for o in ls(f"{PARQUET}/normalized/{day}/") if not o["Key"].split("/")[-1].split("_normalized_")[1].endswith("c.parquet")]
    fam = lambda key: key.split("/")[-1].split("_normalized_")[0]
    runs = {}
    for o in norm:
        runs.setdefault(fam(o["Key"]), []).append(pd.Timestamp(o["LastModified"]).tz_convert("UTC"))
    for k in runs:
        runs[k].sort()
    pairs = [("bysykkel station status", "oslobysykkel", "oslobysykkel", "station_status_"),
             ("vegvesen weather", "vegvesen", "vegvesen", "weather_data_"),
             ("vegvesen travel times", "vegvesen", "vegvesen_travel_times", "travel_times_"),
             ("vegvesen situations", "vegvesen", "vegvesen_traffic_situations", "traffic_situations_"),
             ("avinor (all airports)", "avinor", "avinor", "")]
    rows = []
    for name, folder, family, prefix in pairs:
        raw = [pd.Timestamp(o["LastModified"]).tz_convert("UTC") for o in ls(f"{PARQUET}/{folder}/{day}/{prefix}")
               if not o["Key"].endswith("c.parquet") and (prefix or True)]
        rr, delays = runs.get(family, []), []
        raw = [t for t in raw if rr and t >= rr[0]]  # earlier hours are merged: their per-run files no longer exist
        for t in raw:
            nxt = [r for r in rr if r > t + pd.Timedelta(seconds=3)]  # a run that started after the raw file was written
            if nxt:
                delays.append((nxt[0] - t).total_seconds())
        rows.append(stats(name, "2 raw S3 write -> next normalized file", delays))
        print(name, "raw files", len(raw), "normalized runs", len(rr), flush=True)
    return rows


# ---------------------------------------------------------------------------------------------------- segment 3
def api_probe(url: str, key: str, seconds: int, every: int) -> tuple[list[dict], list[dict]]:
    def get(path):
        r = urllib.request.Request(url.rstrip("/") + path, headers={"X-API-Key": key})
        return json.loads(urllib.request.urlopen(r, timeout=30).read())
    polls, visible, last_seen = [], [], {}
    end_t = time.time() + seconds
    while time.time() < end_t:
        t0 = datetime.now(timezone.utc)
        iso = lambda d: d.strftime("%Y-%m-%dT%H:%M:%S")
        try:
            j = get("/siri/journeys/latest?minutes=5&limit=500")
            newest = max(pd.Timestamp(x["fetched_at"]) for x in j)
            polls.append({"source": "entur siri (API, raw layer)", "t": t0.isoformat(), "age_s": (pd.Timestamp(t0) - newest).total_seconds()})
            if last_seen.get("siri") != newest:
                last_seen["siri"] = newest
                visible.append({"source": "entur siri (API, raw layer)", "visible_lag_s": (pd.Timestamp(t0) - newest).total_seconds()})
        except Exception as e:
            print("siri poll failed", e, flush=True)
        try:  # the normalized path: when the number of observations in the API grows, which normalized file became visible
            day = t0.astimezone(OSLO).strftime("%Y-%m-%d")
            files = sorted(pd.Timestamp(o["LastModified"]).tz_convert("UTC") for o in ls(f"{PARQUET}/normalized/{day}/oslobysykkel_normalized_")
                           if not o["Key"].endswith("c.parquet"))
            q = f"/bikes/availability?start={iso(t0 - timedelta(hours=2))}&end={iso(t0 + timedelta(hours=1))}&bucket=hour"
            total = sum(x["observations"] for x in get(q))
            if "bikes_total" in last_seen and total > last_seen["bikes_total"]:
                pending = [f for f in files if f <= pd.Timestamp(t0) and f > last_seen.get("bikes_file", pd.Timestamp(0, tz="UTC"))]
                if pending:
                    visible.append({"source": "bikes (API, normalized layer)", "visible_lag_s": (pd.Timestamp(t0) - pending[0]).total_seconds()})
                    last_seen["bikes_file"] = pending[0]
            elif "bikes_total" not in last_seen and files:
                last_seen["bikes_file"] = files[-1]
            last_seen["bikes_total"] = total
        except Exception as e:
            print("bikes poll failed", e, flush=True)
        time.sleep(max(every - (datetime.now(timezone.utc) - t0).total_seconds(), 0))
    return polls, visible


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default=None, help="a past Oslo day for segment 1 (default: yesterday)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--files-per-source", type=int, default=120)
    ap.add_argument("--url", default=None, help="API url (default: read from the phd-api stack)")
    ap.add_argument("--probe-seconds", type=int, default=600)
    ap.add_argument("--probe-every", type=int, default=15)
    ap.add_argument("--skip", nargs="*", default=[], choices=["1", "2", "3"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    day = args.day or (datetime.now(OSLO) - timedelta(days=1)).strftime("%Y-%m-%d")
    rows = []
    if "1" not in args.skip:
        rows += segment1(day, args.files_per_source)
    if "2" not in args.skip:
        rows += segment2()
    if "3" not in args.skip:
        from dotenv import dotenv_values
        key = dotenv_values(".env")["PHD_API_KEY"]
        url = args.url
        if not url:
            cf = boto3.Session(profile_name="sam-deployer", region_name="eu-north-1").client("cloudformation")
            url = [o["OutputValue"] for o in cf.describe_stacks(StackName="phd-api")["Stacks"][0]["Outputs"] if o["OutputKey"] == "ApiUrl"][0]
        polls, visible = api_probe(url, key, args.probe_seconds, args.probe_every)
        pd.DataFrame(polls).to_csv(out / "api_polls.csv", index=False)
        p = pd.DataFrame(polls)
        for name, g in p.groupby("source"):
            rows.append(stats(name, "3 age of newest record seen through the API", g["age_s"]))
        v = pd.DataFrame(visible)
        for name, g in v.groupby("source"):
            seg = "3 newest fetched_at -> first seen in the API" if "siri" in name else "3 normalized file written -> its rows first seen in the API"
            rows.append(stats(name, seg + " (poll step 15 s)", g["visible_lag_s"]))
    res = pd.DataFrame(rows)
    res.insert(0, "day_segment1", day)
    res.to_csv(out / "pipeline_latency.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(res.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
