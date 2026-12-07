#!/bin/zsh
# The final run of every analysis of the paper on one frozen data set: local days 2026-11-15 .. LAST_DAY.
# Every analysis writes to prediction/results/final_<LAST_DAY>/<name>/ and logs to .../logs/<name>.log; a failing step is
# recorded in logs/status.txt and the run goes on. Needs the S3 credentials of .env (bike, alert and flight caches, ablation).
#
#   prediction/run_final.sh                         # LAST_DAY = 2026-12-05, holdout 2026-12-01 .. LAST_DAY
#   LAST_DAY=2026-12-15 HOLDOUT_FROM=2026-12-11 prediction/run_final.sh
#   STEPS="links regimes" prediction/run_final.sh   # only the named steps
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
mkdir -p $OUT/logs
echo "last day $LAST_DAY, holdout from $HOLDOUT_FROM, started $(date -u +%FT%TZ)" > $OUT/logs/status.txt
if ls prediction/data/features_*.parquet | sed 's/.*features_//;s/.parquet//' | awk -v d=$LAST_DAY '$0>d' | grep -q .; then
  echo "feature days after $LAST_DAY are in prediction/data: move them away first" | tee -a $OUT/logs/status.txt; exit 1
fi

run() {  # name, python module and arguments
  local name=$1; shift
  if [[ -n "$STEPS" && " $STEPS " != *" $name "* ]]; then return; fi
  echo "$(date -u +%T) start $name" >> $OUT/logs/status.txt
  PYTHONPATH=. .venv/bin/python -u -m "$@" > $OUT/logs/$name.log 2>&1
  echo "$(date -u +%T) $name exit $?" >> $OUT/logs/status.txt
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
# models (about 30-40 minutes each, 16 GB)
run train       prediction.train --data prediction/data --out $OUT/train
run ablation    prediction.ablation --out $OUT/ablation --last-day $LAST_DAY
run niche       prediction.niche_analysis --data prediction/data --out $OUT/niche --holdout-from $HOLDOUT_FROM
run placebo     prediction.traffic_placebo --data prediction/data --out $OUT/traffic_placebo --holdout-from $HOLDOUT_FROM
run radius      prediction.situation_radius --data prediction/data --out $OUT/situation_radius --holdout-from $HOLDOUT_FROM
run alerts      prediction.alert_variants --data prediction/data --out $OUT/alert_variants --holdout-from $HOLDOUT_FROM
run disruptions prediction.disruption_features --data prediction/data --out $OUT/disruptions --holdout-from $HOLDOUT_FROM
run context     prediction.context_ablation --data prediction/data --out $OUT/context_ablation --holdout-from $HOLDOUT_FROM
run classify    prediction.delay_classification --data prediction/data --out $OUT/delay_classification --holdout-from $HOLDOUT_FROM
run bikes       prediction.bike_demand --data prediction/data --out $OUT/bike_demand --holdout-from $HOLDOUT_FROM
echo "$(date -u +%T) ALLDONE" >> $OUT/logs/status.txt
