"""
Scalability and running cost of the system, measured from what it already records (hypothesis H1, chapter 5).

Three parts, because the data sits behind two sets of credentials (logs: the deployer profile; the bucket: the keys of .env):

  logs      CloudWatch Logs Insights over the REPORT line of every Lambda function (invocations, duration, billed
            duration, memory used, per day) and over the nightly job's log streams (wall-clock minutes per night).
  storage   S3 listing of data/parquet/<source>/<day>/ and prediction/: objects and bytes per source and day,
            and the size of the nightly feature tables (rows come from the nightly reports).
  report    joins the two, adds the volume that a nightly run handled (train rows, run minutes), and computes a cost estimate
            from the listed unit prices below (EDIT THEM: they are list prices, not your bill; the bill is in the AWS
            console, Billing, and this script has no access to it) and the same estimate if the volume were 10x.

  AWS_PROFILE=sam-deployer PYTHONPATH=. .venv/bin/python -m prediction.scalability_report logs
  (set -a; source .env; set +a; unset AWS_PROFILE; PYTHONPATH=. .venv/bin/python -m prediction.scalability_report storage)
  PYTHONPATH=. .venv/bin/python -m prediction.scalability_report report
"""
import argparse
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import pandas as pd

REGION = "eu-north-1"
BUCKET = "phdprojectdata"
OUT = Path("prediction/results/scalability")
# list prices in USD (eu-north-1, assumed; edit before quoting a number)
PRICE = {"lambda_gb_second": 0.0000166667, "lambda_request": 0.20 / 1e6, "s3_gb_month": 0.023, "s3_put": 0.005 / 1000,
         "s3_get": 0.0004 / 1000, "fargate_vcpu_hour": 0.04256, "fargate_gb_hour": 0.00467, "logs_gb_ingested": 0.57}
FARGATE_VCPU, FARGATE_GB = 4, 16
STACKS = ["phd-collectors", "phd-normalizer", "phd-api"]


def insights(logs, groups: list[str], query: str, start: datetime, end: datetime) -> pd.DataFrame:
    qid = logs.start_query(logGroupNames=groups, startTime=int(start.timestamp()), endTime=int(end.timestamp()), queryString=query, limit=10000)["queryId"]
    while True:
        r = logs.get_query_results(queryId=qid)
        if r["status"] in ("Complete", "Failed", "Cancelled", "Timeout"):
            break
        time.sleep(2)
    return pd.DataFrame([{f["field"]: f["value"] for f in row if f["field"] != "@ptr"} for row in r.get("results", [])])


def part_logs(days: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cf, logs = boto3.client("cloudformation", region_name=REGION), boto3.client("logs", region_name=REGION)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    rows = []
    existing = {g["logGroupName"] for p in logs.get_paginator("describe_log_groups").paginate() for g in p["logGroups"]}
    for stack in STACKS:
        resources = cf.list_stack_resources(StackName=stack)["StackResourceSummaries"]
        named = {r["LogicalResourceId"].removesuffix("LogGroup"): r["PhysicalResourceId"] for r in resources if r["ResourceType"] == "AWS::Logs::LogGroup"}
        for r in resources:
            if r["ResourceType"] != "AWS::Lambda::Function":
                continue
            name = r["LogicalResourceId"].removesuffix("Function")
            group = named.get(name) or f"/aws/lambda/{r['PhysicalResourceId']}"  # a function may log to a group the template names
            if group not in existing:
                print(f"{name}: no log group {group}")
                continue
            d = insights(logs, [group],
                         "filter @type = 'REPORT' | stats count() as invocations, avg(@duration) as avg_ms, pct(@duration, 95) as p95_ms, "
                         "max(@duration) as max_ms, sum(@billedDuration) as billed_ms, max(@maxMemoryUsed) / 1048576 as max_mb, "
                         "max(@memorySize) / 1048576 as mem_mb by bin(1d) as day", start, end)
            if d.empty:
                print(f"{name}: no REPORT lines in {group}")
                continue
            d["function"] = name
            rows.append(d)
            print(f"{name}: {len(d)} days", flush=True)
    lam = pd.concat(rows, ignore_index=True)
    for c in lam.columns.difference(["day", "function"]):
        lam[c] = pd.to_numeric(lam[c])
    lam.to_csv(OUT / "lambda_daily.csv", index=False)
    nightly = insights(logs, ["/ecs/phd-prediction"], "stats min(@timestamp) as first, max(@timestamp) as last, count(*) as lines by @logStream",
                       end - timedelta(days=60), end)
    if len(nightly):
        nightly["minutes"] = (pd.to_datetime(nightly["last"]) - pd.to_datetime(nightly["first"])).dt.total_seconds() / 60
    nightly.to_csv(OUT / "nightly_runs.csv", index=False)
    print(f"nightly streams: {len(nightly)}")


def part_storage() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name=REGION)
    rows = []
    for prefix in ["data/parquet/", "data/json/", "prediction/"]:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
            for o in page.get("Contents", []):
                m = re.match(r"data/(?:parquet|json)/([^/]+)/(\d{4}-\d{2}-\d{2})/", o["Key"])
                if m:
                    kind = "raw" if "normalized" not in o["Key"] and "/entur_zones" not in o["Key"] else "normalized"
                    rows.append((prefix.split("/")[1] if prefix.startswith("data") else "prediction", m.group(1), m.group(2), kind, o["Size"]))
                elif prefix == "prediction/":
                    rows.append(("prediction", o["Key"].split("/")[1], "", "artifact", o["Size"]))
        print(prefix, len(rows), flush=True)
    d = pd.DataFrame(rows, columns=["area", "source", "day", "kind", "bytes"])
    d.groupby(["area", "source", "day", "kind"]).agg(objects=("bytes", "size"), bytes=("bytes", "sum")).reset_index().to_csv(OUT / "storage_daily.csv", index=False)
    print(d.groupby("source")["bytes"].sum().div(1e9).round(2).sort_values(ascending=False).head(15))


def part_report() -> None:
    lam = pd.read_csv(OUT / "lambda_daily.csv")
    sto = pd.read_csv(OUT / "storage_daily.csv")
    nightly = pd.read_csv(OUT / "nightly_runs.csv") if (OUT / "nightly_runs.csv").exists() else pd.DataFrame()
    lam["gb_s"] = lam["billed_ms"] / 1000 * lam["mem_mb"] / 1024
    full = lam[lam["day"] < lam["day"].max()]  # the last day is partial
    per_fn = full.groupby("function").agg(days=("day", "nunique"), invocations_per_day=("invocations", "mean"), avg_ms=("avg_ms", "mean"),
                                           p95_ms=("p95_ms", "mean"), max_ms=("max_ms", "max"), max_mb=("max_mb", "max"), mem_mb=("mem_mb", "max"),
                                           gb_s_per_day=("gb_s", "mean")).round(1)
    per_fn.to_csv(OUT / "lambda_summary.csv")
    print("LAMBDA (complete days)\n", per_fn.to_string())
    raw = sto[sto["area"] == "parquet"]
    days = sorted(raw["day"].unique())
    recent = raw[raw["day"].between(days[-12], days[-2])]
    per_src = recent.groupby("source").agg(objects_per_day=("objects", lambda s: s.sum() / 10), mb_per_day=("bytes", lambda s: s.sum() / 10 / 1e6)).round(1)
    per_src.to_csv(OUT / "storage_per_source_day.csv")
    print("\nSTORAGE per day by source (10 recent complete days)\n", per_src.sort_values("mb_per_day", ascending=False).to_string())
    total_gb = sto["bytes"].sum() / 1e9
    day_gb = recent["bytes"].sum() / 10 / 1e9
    lam_day = per_fn["gb_s_per_day"].sum() * PRICE["lambda_gb_second"] + per_fn["invocations_per_day"].sum() * PRICE["lambda_request"]  # mean day of each function
    runs = nightly.loc[nightly["minutes"] >= 3, "minutes"] if len(nightly) else pd.Series(dtype=float)  # runs that trained (the first nights only checked for days)
    fargate_night = (runs.median() / 60 if len(runs) else 0.3) * (FARGATE_VCPU * PRICE["fargate_vcpu_hour"] + FARGATE_GB * PRICE["fargate_gb_hour"])
    put_day = per_src["objects_per_day"].sum() * 2  # written once raw/normalised, rewritten once by the compaction (assumption)
    cost = {"lambda_per_day": lam_day, "fargate_nightly_per_day": fargate_night, "s3_storage_per_month": total_gb * PRICE["s3_gb_month"],
            "s3_put_per_day": put_day * PRICE["s3_put"]}
    month = cost["lambda_per_day"] * 30 + cost["fargate_nightly_per_day"] * 30 + cost["s3_storage_per_month"] + cost["s3_put_per_day"] * 30
    share = (per_fn["gb_s_per_day"] * PRICE["lambda_gb_second"] * 30 + per_fn["invocations_per_day"] * PRICE["lambda_request"] * 30).round(2)
    share.to_csv(OUT / "lambda_cost_per_month_by_function.csv", header=["usd_per_month"])
    print("\nLAMBDA cost per month by function (estimate)\n", share.sort_values(ascending=False).to_string())
    est = {"bucket_gb_total": round(total_gb, 1), "gb_per_day": round(day_gb, 2), "nightly_minutes_median": round(float(runs.median()), 1) if len(runs) else None,
           "cost_usd": {k: round(v, 3) for k, v in cost.items()}, "estimated_usd_per_month_without_logs_and_requests_to_read": round(month, 1),
           "if_10x_volume_usd_per_month": round(cost["lambda_per_day"] * 300 + cost["fargate_nightly_per_day"] * 30 * 2 + cost["s3_storage_per_month"] * 10 + cost["s3_put_per_day"] * 300, 1),
           "prices_assumed": PRICE}
    (OUT / "cost_estimate.json").write_text(json.dumps(est, indent=2))
    print("\nESTIMATE (list prices, not the bill)\n", json.dumps(est, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["logs", "storage", "report"])
    ap.add_argument("--days", type=int, default=14)
    a = ap.parse_args()
    {"logs": lambda: part_logs(a.days), "storage": part_storage, "report": part_report}[a.part]()


if __name__ == "__main__":
    main()
