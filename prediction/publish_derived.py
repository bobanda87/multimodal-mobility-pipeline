"""
Save what the analyses computed to S3, in a folder of their own so that it is never mixed with collected data.

Everything goes under  s3://phdprojectdata/derived/<label>/  (default label: today's date):

  results/<analysis>/...   the CSV / JSON of prediction/results/<analysis>/ (and logs/ of the printed tables)
  cache/<file>             the intermediate tables the scripts build once and reuse (alerts, situations, bike rentals,
                           flights, winter weather, ...) from prediction/data/ - NOT the features_*.parquet (those are
                           rebuilt from the collected data by prediction.build_dataset and live in prediction/features/)
  manifest.json            every uploaded file with size, sha256 and the script that wrote it, so a number in the paper
                           can be traced to a script and a file

Nothing under data/ or prediction/ is touched. Existing objects of the same label are overwritten (same label = same snapshot).

  (set -a; source .env; set +a; unset AWS_PROFILE; PYTHONPATH=. .venv/bin/python -m prediction.publish_derived [--label 2026-12-03] [--dry-run])
"""
import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import boto3

BUCKET = "phdprojectdata"
PREFIX = "derived"
RESULTS = Path("prediction/results")
DATA = Path("prediction/data")
# which script wrote which results folder / cache file (the docstring of the script has the command)
WRITER = {
    "ablation": "prediction/ablation.py", "ablation_2026-12-01": "prediction/ablation.py", "niche_2026-12-03": "prediction/niche_analysis.py",
    "links_2026-12-03": "prediction/multimodal_links.py", "traffic_placebo_2026-12-03": "prediction/traffic_placebo.py",
    "links_extra": "prediction/mode_links_extra.py", "disruptions": "prediction/disruption_features.py", "bike_demand": "prediction/bike_demand.py",
    "winter": "prediction/winter_links.py", "situation_radius": "prediction/situation_radius.py", "alert_variants": "prediction/alert_variants.py",
    "transfer_radius": "prediction/transfer_radius.py", "intercity": "prediction/intercity_links.py", "scalability": "prediction/scalability_report.py", "loadtest": "prediction/api_loadtest.py", "bootstrap_check": "prediction/bootstrap_check.py, prediction/compare_intervals.py", "fdr": "prediction/fdr_correction.py", "bike_temperature": "prediction/bike_temperature_robustness.py", "reliability": "monitor/call_report.py, monitor/gap_report.py",
    "context_ablation": "prediction/context_ablation.py", "delay_classification": "prediction/delay_classification.py",
    "mode_regimes": "prediction/mode_regimes.py", "mode_influence": "prediction/mode_influence.py", "equivalence": "prediction/equivalence.py", "hypothesis_links": "prediction/hypothesis_links.py, prediction/snow_check.py, prediction/snow_model.py", "avinor": "prediction/avinor_weather_links.py", "logs": "console output of the scripts",
    "mode_influence_p90": "prediction/mode_influence.py", "intercity_robustness": "prediction/intercity_robustness.py",
    "precip_share": "prediction/precip_share.py", "figures": "prediction/mode_graph.py",
    "traffic_radius": "prediction/traffic_radius.py", "tt500": "prediction/traffic_radius.py", "holiday_regime": "prediction/holiday_regime.py",
    "train": "prediction/train.py", "niche": "prediction/niche_analysis.py", "traffic_placebo": "prediction/traffic_placebo.py",
    "links": "prediction/multimodal_links.py", "pipeline_latency": "prediction/pipeline_latency.py",
    "avinor_late1": "prediction/avinor_weather_links.py", "avinor_late5": "prediction/avinor_weather_links.py",
    "IZVESTAJ_ZA_MODEL.md": "report written from the results of the same folder",
    "loadtest_limit10": "prediction/api_loadtest.py", "loadtest_siri_windows": "prediction/api_loadtest.py",
    "context_ablation_0911": "prediction/context_ablation.py", "zone_sensitivity": "prediction/zone_sensitivity.py", "zone_stop_agg.parquet": "prediction/zone_sensitivity.py",
    "alerts.parquet": "prediction/disruption_features.py", "situations.parquet": "prediction/disruption_features.py",
    "bike_15min.parquet": "prediction/multimodal_links.py", "osl_flights.parquet": "prediction/mode_links_extra.py",
    "winter_combined.parquet": "prediction/winter_links.py", "osl_flights_w0.parquet": "prediction/avinor_weather_links.py", "winter_weather_osl_raw.parquet": "prediction/avinor_weather_links.py",
}


def writer_of(rel: Path) -> str:
    base = lambda k: k.split("_20")[0].split(".")[0]
    if len(rel.parts) == 1 and rel.suffix in (".csv", ".json", ".txt"):
        return "prediction/train.py"  # the first model run writes its tables straight into prediction/results/
    if rel.name.startswith("osl_flights_w"):
        return "prediction/avinor_weather_links.py"
    if rel.parts[0].startswith("final_") and len(rel.parts) > 1:  # prediction/run_final.sh: final_<day>/<analysis>/...
        rel = Path(*rel.parts[1:])
    for name in (rel.parts[0], rel.name):
        if name in WRITER:
            return WRITER[name]
    return next((v for k, v in WRITER.items() if base(rel.parts[0]) == base(k) or base(rel.name) == base(k)), "unknown")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default=date.today().isoformat())
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    files = [("results", p, p.relative_to(RESULTS)) for p in sorted(RESULTS.rglob("*")) if p.is_file()]
    files += [("cache", p, p.relative_to(DATA)) for p in sorted(DATA.glob("*")) if p.is_file() and not p.name.startswith("features_")
              and p.suffix in (".parquet", ".csv", ".json")]
    s3 = boto3.client("s3")
    manifest = []
    for kind, path, rel in files:
        key = f"{PREFIX}/{args.label}/{kind}/{rel.as_posix()}"
        manifest.append({"key": key, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "written_by": writer_of(rel)})
        if not args.dry_run:
            s3.upload_file(str(path), BUCKET, key)
    total = sum(m["bytes"] for m in manifest) / 1e6
    print(f"{len(manifest)} files, {total:.1f} MB -> s3://{BUCKET}/{PREFIX}/{args.label}/" + (" (dry run)" if args.dry_run else ""))
    if not args.dry_run:
        s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/{args.label}/manifest.json", Body=json.dumps(manifest, indent=1).encode())
    unknown = [m["key"] for m in manifest if m["written_by"] == "unknown"]
    if unknown:
        print("no writer known for:", *unknown, sep="\n  ")


if __name__ == "__main__":
    main()
