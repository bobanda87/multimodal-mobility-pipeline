"""
Share of model rows with precipitation per day (the sentence on rainy days in 4.6.6.2).

A row counts when its weather station reported a valid precipitation value (not null and at most 50 mm/h, the same limit
as the model data); the share is rows with precipitation > 0 among those rows.

  PYTHONPATH=. .venv/bin/python -m prediction.precip_share --results prediction/results/final_2026-12-25

Writes <results>/precip_share/precip_share.csv (one row per day) and prints a summary by period.
"""
import argparse
from pathlib import Path

import duckdb

FEATURES = "prediction/data/features_*.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--split", default="2026-11-29", help="first day of the wetter period")
    args = ap.parse_args()

    df = duckdb.sql(f"""
        SELECT regexp_extract(filename, 'features_(.*)\\.parquet', 1) AS day,
               count(*) AS rows,
               count(*) FILTER (WHERE wx_precip IS NOT NULL AND wx_precip <= 50) AS rows_with_weather,
               100 * avg(CASE WHEN wx_precip > 0 THEN 1.0 ELSE 0 END)
                   FILTER (WHERE wx_precip IS NOT NULL AND wx_precip <= 50) AS pct_precip
        FROM read_parquet('{FEATURES}', filename = true)
        GROUP BY 1 ORDER BY 1""").df()
    df["pct_precip"] = df.pct_precip.round(1)

    out = Path(args.results) / "precip_share"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "precip_share.csv", index=False)

    full = df[df.rows > df.rows.median() * 0.2]
    first, second = full[full.day < args.split], full[full.day >= args.split]
    print(df.to_string(index=False))
    for name, part in (("before " + args.split, first), ("from " + args.split, second)):
        print(f"{name}: {len(part)} days, {part.pct_precip.min()}-{part.pct_precip.max()} %, "
              f"days >= 10 %: {(part.pct_precip >= 10).sum()}")


if __name__ == "__main__":
    main()
