# Delay prediction (multimodal)

Predicts the arrival delay of public transport at upcoming stops from what SIRI ET knows `horizon` seconds before
the aimed arrival, with weather (Vegvesen) and Oslo Bysykkel as additional modalities. All of this runs locally, on the data in S3.

    # one-off reference tables (stops/routes from the Entur GTFS export, weather stations from Vegvesen, bike stations)
    PYTHONPATH=. python -m prediction.make_reference stops <gtfs-norway.zip>
    PYTHONPATH=. python -m prediction.make_reference weather
    PYTHONPATH=. python -m prediction.make_reference bikes

    # 1. the table: one Parquet per local day in prediction/data/ (about 15 s per day, reads S3 directly with DuckDB)
    PYTHONPATH=. python -m prediction.build_dataset --start 2026-11-15 --end 2026-11-30

    # 2. baselines, LightGBM, ablation, bootstrap, SHAP -> prediction/results/
    PYTHONPATH=. python -m prediction.train

Memory: DuckDB is limited to 9 GB (`--memory`), so a 16 GB laptop works; nothing but the final table is stored locally
(`prediction/data/` and `prediction/results/` are not in git).

## What one row is
(trip, upcoming stop, horizon 5/15/30 min). `target` is the delay that SIRI later reports as recorded;
`exp_delay` is what Entur expected at prediction time (the baseline to beat); `last_delay` is the delay at the last stop
already passed. Every feature comes from a state fetched at or before the prediction time (ASOF joins on `fetched_at`),
stops already passed are dropped, bikes use the last completed 5 minute bin and weather its newest observation (max 2 h).
`tests/test_prediction_features.py` checks this against a hand-built trip.

## Model and evaluation
* The model predicts the correction `target - exp_delay`, so "learns nothing" equals the Entur baseline.
* Baselines: Entur's estimate, persistence of the last delay, zero, historical mean (line, hour, horizon).
* Split: by trip start time into 60/20/20 with a 3 h embargo before each boundary, never random, no trip in two sets.
* Row caps (`train.load`, `--max-rows`, the nightly job): a group of days over its cap keeps a share of its trips,
  chosen by a hash of `trip_id` and the operating day, so a kept trip is whole and every day keeps different journeys.
  Until 2026-12-26 the hash was of `trip_id` alone; the same timetabled journey keeps its `trip_id` on most days
  (80-87 % shared between two days), so every day kept the same journeys and a capped 32-day window saw about 12 %
  of the distinct journeys. Results from capped runs before that date are affected.
* Ablation: `siri`, `+weather`, `+bikes`, `+weather+bikes`, all tested on the same rows; the bike columns exist only
  near Bysykkel stations, so `metrics_bike_area.csv` repeats the comparison there.
* Metrics: MAE, RMSE, median, p90, share within 60/180 s, bias; per horizon and mode; paired trip-level bootstrap
  (1000 resamples, 95 %) of the MAE difference against Entur and against the SIRI-only model; SHAP on a test sample.

## Ablation: which data sources earn their place (`ablation.py`)
Downloads the feature tables the nightly job has built, splits them the way the nightly job does (the last third of the
days, at most 3, is the holdout), trains all six configurations (SIRI only, +weather, +bikes, +traffic, +weather+bikes,
all) and writes to the output folder: `metrics_overall.csv`, `metrics_by_horizon.csv`, `metrics_by_mode.csv` and
`summary.json` (days, row counts, best iterations, paired trip-level bootstrap of every configuration against Entur and
of every added source against the SIRI-only model). It takes about 30 minutes on a laptop and needs 16 GB of memory.

    set -a; . ./.env; set +a            # S3 credentials (the deployer profile cannot list the bucket)
    PYTHONPATH=. .venv/bin/python -m prediction.ablation --out prediction/results/ablation_2026-11-21
    # optional: --holdout-days 3

Run it again when more days have accumulated and keep each result in its own folder (`prediction/results/` is not in git).

## Reading the results and checking the system
* `prediction/report_nights.py`: one line per night (days, train and holdout days, MAE of Entur / that night's model /
  the champion, promoted or not), the feature days in S3 and the champion; `--last` adds the bootstrap of the newest night.

      set -a; . ./.env; set +a
      PYTHONPATH=. .venv/bin/python -m prediction.report_nights --last

* `monitor/health_round.sh [minutes]`: one health round of the whole pipeline (stale sources, errors in all log groups,
  failed calls per source, memory of the hourly compaction); runs with the `sam-deployer` profile in about two minutes.

## Where the extra sources help: `niche_analysis.py`
The plain ablation averages over all rows and finds no gain from weather, bikes or traffic. This script looks per
condition (precipitation, temperature, wind, road congestion, empty bike station): the bias of the SIRI-only model
with a trip-level interval, the MAE difference of the model with the extra source, and a (day, hour) cell correlation.
It trains four models on the earlier days and tests on the later days (about 40 minutes, 16 GB):

    PYTHONPATH=. .venv/bin/python -m prediction.niche_analysis --data prediction/data \
        --out prediction/results/niche_2026-12-03 --holdout-from 2026-11-28

`prediction/data` holds the feature tables (`prediction/nightly.py download_window` or the S3 folder `prediction/features/`).
Result of 2026-12-03: road traffic helps buses and trams on congested roads (bias of the SIRI-only model 16 s on free
roads, 68 s on jammed ones; the traffic model is 1 to 3 s better in every bin); weather and bikes do not help.

## Is the traffic gain real, and what links exist at all? (`traffic_placebo.py`, `multimodal_links.py`)
* `traffic_placebo.py` compares the SIRI-only model with a fine clock (minute of the day) against the same model plus the
  traffic features of the site near the stop, and against a placebo whose traffic features are shuffled among rows of the
  same 15 minutes. About 85% of the gain survives the shuffle test only with the real, local value
  (`--holdout-from 2026-11-28`, about 40 minutes, 16 GB).
* `multimodal_links.py` removes the (weekday, hour) mean of each series (weather, bike rentals, road congestion, delays)
  and correlates what is left at city level (15-minute bins) and at station level (rentals at a station against the
  delay of vehicles within 300 m, lags -60..+60 min, bootstrap over days). It needs the S3 credentials (bike data).

## More links with a mechanism (`bike_demand.py`, `mode_links_extra.py`, `disruption_features.py`, `winter_links.py`)
* `bike_demand.py`: the other direction, rentals of a station in the next 15 minutes from clock, own history, weather,
  public transport delay and traffic (Poisson LightGBM; also the city total and the bias by rain).
* `mode_links_extra.py`: a late metro/tram/train against the buses at the same hub, and OSL flights against the delay of
  rail and buses near the airport.
* `disruption_features.py`: Entur alerts and Vegvesen road situations (read from the raw files, with place and period) as
  inputs, without looking ahead; gain and bias on the rows that carry a flag.
* `winter_links.py`: frost in the static study's winter data (only the road temperature is filled there).

## Not in this version
Road travel times (Vegvesen) and flights (Avinor) are collected but not joined: the travel time sites have no
coordinates in our data, and flights only matter near the airport. They are the next modalities.

## Do we retrain every day?
No. LightGBM has no "fine-tuning" in the neural network sense; a new model is trained from scratch in minutes.
* **For the paper** one fixed experiment: a frozen date range, one split, results reproducible from the tag.
* **For a running service** retrain on a schedule (weekly is a sensible start) on a rolling window of the last
  4 to 6 weeks, and compare it on the newest days against the model in use before replacing it. Daily retraining gains
  little unless the monitoring below shows drift.
* **Monitoring the model** (to add when it is served): MAE of the last days against the Entur baseline, per horizon;
  when the gain over Entur shrinks or the error rises, retrain.

## Training window (`window_check.py`)
The nightly window was 35 days until 2026-12-26, and from 20.11 to 26.12 no challenger beat the model trained on 4 days
(15.-18.11). On the same holdout (23.-25.12, 2.9 M rows, Entur 81.2 s MAE) with the nightly pipeline: the champion
73.1 s, the same 4 days retrained 73.4 s, 19.-22.12 (4 days) 70.0 s, 09.-22.12 (14 days) 76.8 s, 21.11.-22.12 (32 days)
75.9 s. Long windows stop early (144-189 iterations against 420-817). The window is now 6 days (4 training, 2 holdout).
The holdout is Christmas and the days before it the school break, so the 4 recent days also match its regime.

## Nightly job on ECS Fargate (`nightly.py`, `Dockerfile`, `template.yaml`)
Every night at 04:00 (Europe/Oslo) a Fargate task builds the feature tables of the new complete days (to
`s3://<bucket>/prediction/features/`), trains a challenger on the last 6 days except the newest 2, tests it and the
model in use (the champion) on those 2 days, and promotes the challenger only if the paired trip-level bootstrap puts
it clearly below the champion's error. Reports go to `prediction/models/<stamp>/report.json`, the champion is named in
`prediction/champion.json`, metrics go to CloudWatch (namespace `Prediction`: Mae per model and horizon, Promoted,
GainVsEntur). It trains every night as soon as there are two complete days (the holdout is a third of the days, at most 3, at least 1); with fewer it only logs that it skipped. A result on the first few days only shows that the pipeline works. The task role can write only below `prediction/`.

Cost estimate (not measured): 4 vCPU and 16 GB for about 20 minutes a night is on the order of 0.1 USD a day.
EC2 is not needed; ECR only stores the image.

    # one-off: repository, then build and push (arm64), then the stack
    aws ecr create-repository --repository-name phd-prediction
    docker buildx build --platform linux/arm64 -f prediction/Dockerfile -t <acct>.dkr.ecr.eu-north-1.amazonaws.com/phd-prediction:<tag> --push .
    aws cloudformation deploy --stack-name phd-prediction --template-file prediction/template.yaml --capabilities CAPABILITY_IAM \
        --parameter-overrides ImageUri=<acct>.dkr.ecr.eu-north-1.amazonaws.com/phd-prediction:<tag> SubnetIds=<subnet-a>,<subnet-b>
    # first time only, with an administrator (not the deployer): the ECS service-linked role, else RunTask fails with
    # "Unable to assume the service linked role":  aws iam create-service-linked-role --aws-service-name ecs.amazonaws.com
    # the schedule is created DISABLED; run once by hand (Outputs: RunNow), read /ecs/phd-prediction, then ScheduleState=ENABLED

### Reading the logs and errors of the job
The task writes to CloudWatch Logs, group `/ecs/phd-prediction` (90 days), stream prefix `nightly/`. A failure is an
`ERROR: nightly prediction job failed` line with the traceback above it, a `Failed=1` metric and exit code 1.

    aws logs tail /ecs/phd-prediction --since 3h                       # the last run
    aws logs filter-log-events --log-group-name /ecs/phd-prediction --start-time $(( ($(date +%s)-86400)*1000 )) \
        --filter-pattern '?ERROR ?Traceback ?skipped' --query 'events[].message' --output text
    aws ecs list-tasks --cluster <Cluster output> --desired-status STOPPED             # recent runs
    aws ecs describe-tasks --cluster <Cluster output> --tasks <task arn> --query 'tasks[].[stoppedReason,containers[0].exitCode]'

Reasons a task fails without any log line (image cannot be pulled, out of memory, no capacity) are only in
`stoppedReason` of `describe-tasks` (`OutOfMemoryError: Container killed due to memory usage` means a larger `Memory`).
Lines that are not errors: `skipped: N days, need M` (fewer than two complete days) and the JSON report at the end of a run.
Metrics (console: CloudWatch -> All metrics -> `Prediction`): `Failed`, `Skipped`, `Promoted`, `TrainRows`, `GainVsEntur`,
and `Mae` per `Model` and `Horizon`. Where the other logs are read: `monitor/README.md`.

### Radius, zero-delay and intercity checks
Each is its own script and prints a table; results go to `prediction/results/<name>/` (not in git).

    PYTHONPATH=. .venv/bin/python -m prediction.situation_radius --holdout-from 2026-11-28   # situations at 300/500/700 m + placebo
    PYTHONPATH=. .venv/bin/python -m prediction.alert_variants --holdout-from 2026-11-28     # alerts with and without delay 0
    PYTHONPATH=. .venv/bin/python -m prediction.transfer_radius                              # rail -> bus at 100/300/500 m, 3 designs
    PYTHONPATH=. .venv/bin/python -m prediction.intercity_links                              # Oslo city -> long-distance rail/bus, flights

`alert_variants` needs the S3 credentials of `.env` only if `alerts.parquet` is not cached; the others read `prediction/data`.

### Context, regimes, flights, scale, publishing
    PYTHONPATH=. .venv/bin/python -m prediction.context_ablation --holdout-from 2026-11-28     # SIRI -> +regime -> +network -> +weather -> +traffic -> +bikes, by regime, SHAP
    PYTHONPATH=. .venv/bin/python -m prediction.delay_classification --holdout-from 2026-11-28 # "late by more than 3 / 5 minutes", warnings
    PYTHONPATH=. .venv/bin/python -m prediction.mode_regimes                                   # co-movement of the modes and weather effects by regime
    PYTHONPATH=. .venv/bin/python -m prediction.mode_influence                                 # does one mode lead another: lags inside the day, event study of delay episodes    (set -a; source .env; set +a; unset AWS_PROFILE; PYTHONPATH=. .venv/bin/python -m prediction.avinor_weather_links)   # weather / city delay -> OSL flight delay, new pipeline and winter (raw weather files read in memory)
    PYTHONPATH=. .venv/bin/python -m prediction.equivalence --final prediction/results/final_2026-12-05 --out prediction/results/final_2026-12-05/equivalence   # is a link negligible: interval inside +-SESOI
    PYTHONPATH=. .venv/bin/python -W ignore -m prediction.hypothesis_links --out prediction/results/final_2026-12-10/hypothesis_links   # further links for the six hypotheses (H1-H6), exploratory
    PYTHONPATH=. .venv/bin/python -W ignore -m prediction.snow_check --out prediction/results/final_2026-12-10/hypothesis_links   # checks of precipitation in frost -> bus delay
    PYTHONPATH=. .venv/bin/python -W ignore -m prediction.snow_model --out prediction/results/final_2026-12-10/hypothesis_links   # does weather help the model in those hours
    PYTHONPATH=. .venv/bin/python -m prediction.mode_influence --episode-pct 0.90 --out prediction/results/final_2026-12-10/mode_influence_p90   # event study with a milder episode threshold
    PYTHONPATH=. .venv/bin/python -m prediction.intercity_robustness --out prediction/results/final_2026-12-10/intercity_robustness   # Oslo -> far traffic: by line, by day, trip weighted, partial r on Trondheim, n_eff
    PYTHONPATH=. .venv/bin/python -m prediction.holiday_regime --out prediction/results/final_2026-12-25/holiday_regime   # Christmas and the week before: service, delay, rush ratio against ordinary days
    (set -a; source .env; set +a; unset AWS_PROFILE; PYTHONPATH=. .venv/bin/python -m prediction.traffic_radius --build)   # travel times for stops 300-500 m from a road segment -> prediction/data/tt500_*.parquet
    PYTHONPATH=. .venv/bin/python -m prediction.traffic_radius --model --holdout-from 2026-12-06 --out prediction/results/final_2026-12-10/traffic_radius   # traffic gain at 150 / 300 / 500 m
    AWS_PROFILE=sam-deployer PYTHONPATH=. .venv/bin/python -m prediction.scalability_report logs    # Lambda and nightly-job usage from Logs Insights
    (set -a; source .env; set +a; unset AWS_PROFILE; PYTHONPATH=. .venv/bin/python -m prediction.scalability_report storage)   # S3 objects and bytes per source and day
    PYTHONPATH=. .venv/bin/python -m prediction.scalability_report report                           # joins both, cost estimate at list prices (edit PRICE; not the bill)
    (set -a; source .env; set +a; unset AWS_PROFILE; PYTHONPATH=. .venv/bin/python -m prediction.publish_derived)   # results and caches -> s3://phdprojectdata/derived/<date>/ with manifest.json
    PYTHONPATH=. .venv/bin/python -m prediction.api_loadtest --url <ApiUrl> [--cold-wait-min 15]   # load test of the API (PHD_API_KEY from .env); stops at >5% failed; mind the shared 10-execution Lambda limit
    PYTHONPATH=. .venv/bin/python -m prediction.bike_temperature_robustness   # temperature vs bikes in use in the four winter windows: why the sign changes (9 variants, bootstrap over days)
    PYTHONPATH=. .venv/bin/python -m prediction.bootstrap_check   # is the day the right bootstrap unit? days vs weekday/weekend vs blocks of 3/7 days, autocorrelation of daily means
    PYTHONPATH=. .venv/bin/python -m prediction.compare_intervals --old <dir> --new <dir>   # shift of the bounds, width and 'contains 0' between two runs of the same analysis
    PYTHONPATH=. .venv/bin/python -m prediction.fdr_correction --final prediction/results/final_2026-12-05 --out prediction/results/final_2026-12-05/fdr   # how many 'significant' links survive Benjamini-Hochberg (p approximated from the interval)

`derived/` is only for what the analyses compute; collected data (`data/`) and the normalised files are never written by these scripts.
