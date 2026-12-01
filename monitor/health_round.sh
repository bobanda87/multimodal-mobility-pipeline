#!/bin/bash
# One health round: monitor Lambda, errors in every log group of the stacks (one Logs Insights query), calls per
# source and memory of the hourly compaction. The nightly job is checked with prediction.report_nights.
#   monitor/health_round.sh [window minutes, default 370]          (AWS_PROFILE=sam-deployer unless set)
# A clean round: "stale": [], no rows under the error scan, failed 0 (single failed calls of Bysykkel/SIRI are
# transient), Max Memory Used far below 2048 MB.
M=${1:-370}
export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH AWS_PROFILE=${AWS_PROFILE:-sam-deployer} AWS_DEFAULT_REGION=eu-north-1 PYTHONPATH=. POLARS_SKIP_CPU_CHECK=1
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
cd "$(dirname "$0")/.."
NOW=$(date +%s); OUT=$(mktemp)
echo "### $(date -u +%Y-%m-%dT%H:%M:%SZ) window $M min"
echo -n "monitor: "
aws lambda invoke --function-name "$(aws cloudformation describe-stack-resource --stack-name phd-collectors --logical-resource-id DataMonitorFunction --query StackResourceDetail.PhysicalResourceId --output text)" --cli-binary-format raw-in-base64-out --payload '{"dry_run": true}' $OUT >/dev/null 2>&1
.venv/bin/python -c "import json;d=json.load(open('$OUT'));print(json.dumps({k:d.get(k) for k in ('checks','stale','events')},default=lambda o:len(o)))" 2>&1 | cut -c1-300
echo "--- error lines per log group (Insights); no rows = none"
GR=($(aws logs describe-log-groups --query 'logGroups[?starts_with(logGroupName, `phd-`) || starts_with(logGroupName, `/aws/lambda/phd-`) || starts_with(logGroupName, `/ecs/phd`)].logGroupName' --output text))
Q=$(aws logs start-query --log-group-names "${GR[@]}" --start-time $((NOW - M*60)) --end-time $NOW --query-string 'filter @message like /ERROR|Traceback|timed out|Runtime.ExitError|out of memory/ | stats count(*) as n by @log' --query queryId --output text)
for i in $(seq 1 60); do s=$(aws logs get-query-results --query-id $Q --query status --output text); [ "$s" = Complete ] && break; sleep 5; done
echo "query status: $s"; aws logs get-query-results --query-id $Q --query results --output text
echo "--- call stats"
.venv/bin/python -m monitor.call_report --since "$(date -u -v-${M}M +%Y-%m-%dT%H:%M)" 2>&1 | grep -v Warn | tail -16
echo "--- hourly compaction (last 3h)"
aws logs filter-log-events --log-group-name $(aws logs describe-log-groups --log-group-name-prefix /aws/lambda/phd-normalizer-CompactHourly --query 'logGroups[0].logGroupName' --output text) --start-time $(( (NOW - 3*3600) * 1000 )) --filter-pattern REPORT --query 'events[].message' --output text 2>/dev/null | grep -o "Max Memory Used: [0-9]* MB"
echo "### finished"
