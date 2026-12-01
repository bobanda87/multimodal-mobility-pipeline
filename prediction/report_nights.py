"""
What the nightly job has done so far: one line per night from prediction/models/*/report.json, the feature days in
S3 and the champion in use.

  PYTHONPATH=. .venv/bin/python -m prediction.report_nights            # S3 credentials from .env
  PYTHONPATH=. .venv/bin/python -m prediction.report_nights --last     # also the bootstrap of the newest night

MAE is in seconds on the holdout days of that night: Entur's own estimate (`entur`), the model trained that night
(`challenger`) and the model in use before it (`champion`).
"""
import argparse
import json

import boto3
from dotenv import load_dotenv

from prediction.s3db import BUCKET, REGION

PREFIX = "prediction"


def _keys(s3, prefix: str) -> list[str]:
    return sorted(o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix)
                  for o in page.get("Contents", []))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--last", action="store_true", help="print the details of the newest report")
    args = ap.parse_args()
    load_dotenv()
    s3 = boto3.client("s3", region_name=REGION)
    reports = [k for k in _keys(s3, f"{PREFIX}/models/") if k.endswith("report.json")]
    last = None
    for key in reports:
        r = json.loads(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())
        mae = {k: round(v, 1) for k, v in r.get("mae", {}).items()}
        gain = f"{100 * (1 - mae['challenger'] / mae['entur']):.0f}%" if {"challenger", "entur"} <= mae.keys() else ""
        print(key.split("/")[2][:8], f"days {len(r.get('days', []))}", f"train {len(r.get('train_days', []))}",
              f"holdout {r.get('holdout_days')}", mae, gain, "PROMOTED" if r.get("promoted") else "-")
        last = r
    features = _keys(s3, f"{PREFIX}/features/")
    if features:
        print(len(features), "feature days:", features[0][-18:-8], "..", features[-1][-18:-8])
    champion = json.loads(s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}/champion.json")["Body"].read())
    print("champion:", {k: champion[k] for k in ("model_key", "train_days", "holdout_mae", "entur_mae")})
    if args.last and last:
        print(json.dumps({k: v for k, v in last.items() if k.startswith("challenger_vs_") or k in ("train_rows", "holdout_rows")}, indent=2))


if __name__ == "__main__":
    main()
