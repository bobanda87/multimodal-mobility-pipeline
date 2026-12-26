#!/bin/zsh
# The final run of every analysis of the paper on one frozen data set: local days 2026-11-15 .. LAST_DAY.
# Every analysis writes to prediction/results/final_<LAST_DAY>/<name>/ and logs to .../logs/<name>.log; a failing step is
# recorded in logs/status.txt and the run goes on. Needs the S3 credentials of .env (bike, alert and flight caches, ablation).
#
#   prediction/run_final.sh                         # LAST_DAY = 2026-12-05, holdout 2026-12-01 .. LAST_DAY
#   LAST_DAY=2026-12-15 HOLDOUT_FROM=2026-12-11 prediction/run_final.sh
#   STEPS="links regimes" prediction/run_final.sh   # only the named steps
#   SKIP="context0911" prediction/run_final.sh      # every step but the named ones
#
# Before a new LAST_DAY: build the missing feature days (prediction.build_dataset) and move the caches that depend on the
# days (prediction/data/alerts.parquet, situations.parquet, bike_15min.parquet, osl_flights.parquet) out of the way.
# Bootstrap: 5,000 resamples of days for correlations and effects, 2,000 of trips for models (500 for PR-AUC).
cd "${0:A:h}/.." || exit 1
export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH
set -a; source .env; set +a; unset AWS_PROFILE
LAST_DAY=${LAST_DAY:-2026-12-05}
HOLDOUT_FROM=${HOLDOUT_FROM:-2026-12-01}
OUT=prediction/results/final_$LAST_DAY
NDAYS=$(( ($(date -j -f %Y-%m-%d $LAST_DAY +%s) - $(date -j -f %Y-%m-%d 2026-11-15 +%s)) / 86400 + 1 ))   # days in the period
mkdir -p $OUT/logs
echo "last day $LAST_DAY, holdout from $HOLDOUT_FROM, started $(date -u +%FT%TZ)" > $OUT/logs/status.txt
if ls prediction/data/features_*.parquet | sed 's/.*features_//;s/.parquet//' | awk -v d=$LAST_DAY '$0>d' | grep -q .; then
  echo "feature days after $LAST_DAY are in prediction/data: move them away first" | tee -a $OUT/logs/status.txt; exit 1
fi

run() {  # name, python module and arguments
  local name=$1; shift
  if [[ -n "$STEPS" && " $STEPS " != *" $name "* ]]; then return; fi
  if [[ -n "$SKIP" && " $SKIP " == *" $name "* ]]; then return; fi
  echo "$(date -u +%T) start $name" >> $OUT/logs/status.txt
  PYTHONPATH=. .venv/bin/python -u -m "$@" > $OUT/logs/$name.log 2>&1
  local code=$?  # before $(date), which would reset $?
  echo "$(date -u +%T) $name exit $code" >> $OUT/logs/status.txt
}

# links between the modes and weather (cheap)
run links       prediction.multimodal_links --data prediction/data --out $OUT/links
run extra       prediction.mode_links_extra --data prediction/data --out $OUT/links_extra
run transfer    prediction.transfer_radius --data prediction/data --out $OUT/transfer_radius
run intercity   prediction.intercity_links --data prediction/data --out $OUT/intercity
run regimes     prediction.mode_regimes --data prediction/data --out $OUT/mode_regimes
run influence   prediction.mode_influence --data prediction/data --out $OUT/mode_influence
run avinor      prediction.avinor_weather_links --out $OUT/avinor
run biketemp    prediction.bike_temperature_robustness --out $OUT/bike_temperature
run winter      prediction.winter_links --out $OUT/winter
run equivalence prediction.equivalence --final $OUT --out $OUT/equivalence
run bootcheck   prediction.bootstrap_check --data prediction/data --out $OUT/bootstrap_check
run holiday     prediction.holiday_regime --data prediction/data --out $OUT/holiday_regime   # Christmas and the week before against ordinary days
# models (about 30-40 minutes each, 16 GB)
run train       prediction.train --data prediction/data --out $OUT/train --max-rows 8000000   # all days do not fit in 16 GB
run ablation    prediction.ablation --out $OUT/ablation --last-day $LAST_DAY
run niche       prediction.niche_analysis --data prediction/data --out $OUT/niche --holdout-from $HOLDOUT_FROM
run placebo     prediction.traffic_placebo --data prediction/data --out $OUT/traffic_placebo --holdout-from $HOLDOUT_FROM
run radius      prediction.situation_radius --data prediction/data --out $OUT/situation_radius --holdout-from $HOLDOUT_FROM
run alerts      prediction.alert_variants --data prediction/data --out $OUT/alert_variants --holdout-from $HOLDOUT_FROM
run disruptions prediction.disruption_features --data prediction/data --out $OUT/disruptions --holdout-from $HOLDOUT_FROM
run context     prediction.context_ablation --data prediction/data --out $OUT/context_ablation --holdout-from $HOLDOUT_FROM
run context0911 prediction.context_ablation --data prediction/data --out $OUT/context_ablation_0911 --holdout-from 2026-12-09 --holdout-to 2026-12-11 --max-hold-rows 3000000   # the test days and rows of the ablation step (Table 19), by mode
run classify    prediction.delay_classification --data prediction/data --out $OUT/delay_classification --holdout-from $HOLDOUT_FROM
run bikes       prediction.bike_demand --data prediction/data --out $OUT/bike_demand --holdout-from $HOLDOUT_FROM
# further tests of the hypotheses and robustness checks (snow_check includes the locked confirmation on the days from 2026-12-11)
run hypothesis   prediction.hypothesis_links --out $OUT/hypothesis_links
run snowcheck    prediction.snow_check --out $OUT/hypothesis_links
run snowmodel    prediction.snow_model --out $OUT/hypothesis_links
run influence    prediction.mode_influence --data prediction/data --out $OUT/mode_influence   # again: alerts.parquet exists now
run influence90  prediction.mode_influence --data prediction/data --out $OUT/mode_influence_p90 --episode-pct 0.90
run intercityrob prediction.intercity_robustness --data prediction/data --out $OUT/intercity_robustness
run ttbuild      prediction.traffic_radius --build --data prediction/data
run ttradius     prediction.traffic_radius --model --data prediction/data --holdout-from $HOLDOUT_FROM --out $OUT/traffic_radius
run avlate1      prediction.avinor_weather_links --out $OUT/avinor_late1 --late-min 1
run avlate5      prediction.avinor_weather_links --out $OUT/avinor_late5 --late-min 5
run equivalence  prediction.equivalence --final $OUT --out $OUT/equivalence   # again, with every result in place
run fdr          prediction.fdr_correction --final $OUT --out $OUT/fdr
# pipeline: segments 1-2 of the latency (segment 3 polls the live API), completeness of every source over the whole period
run latency      prediction.pipeline_latency --day $LAST_DAY --out $OUT/pipeline_latency --skip 3
run gaps         monitor.gap_report --start 2026-11-15 --end $LAST_DAY --list
# CloudWatch (calls, Lambda usage) needs the deployment profile instead of the S3 keys of .env
UNTIL=$(TZ=Europe/Oslo date -j -f "%Y-%m-%d %H:%M:%S" "$LAST_DAY 23:59:59" +%s); UNTIL=$(date -u -r $((UNTIL + 1)) +%Y-%m-%dT%H:%M)
(unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; export AWS_PROFILE=sam-deployer
 run calls       monitor.call_report --since 2026-11-14T23:00 --until $UNTIL --by-day
 run scalelogs   prediction.scalability_report logs --days $NDAYS)
run scalestore   prediction.scalability_report storage --days $NDAYS
run scalereport  prediction.scalability_report report
echo "$(date -u +%T) ALLDONE" >> $OUT/logs/status.txt
