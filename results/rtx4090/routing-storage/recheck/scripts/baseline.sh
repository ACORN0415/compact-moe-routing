#!/bin/bash
# 기저 프로필: 잠금 아래에서 10분 유휴(감시만) + 5분 프로브(10 Hz). 다른 벤치가 끼지 않도록 잠금을 쥔다.
D=/home/devel/Projects/compact-moe-routing/results/rtx4090/routing-storage/recheck
flock -x /tmp/rtx4090-research.lock bash -c "
echo idle_start \$(date '+%F %T') load=\$(cut -d' ' -f1-3 /proc/loadavg)
$D/scripts/monitor.sh start baseline
sleep 600
echo probe_start \$(date '+%F %T') load=\$(cut -d' ' -f1-3 /proc/loadavg)
/home/devel/Projects/cmr-venv/bin/python $D/scripts/probe.py $D/monitor/probe-baseline.csv --seconds 300
echo probe_end \$(date '+%F %T') load=\$(cut -d' ' -f1-3 /proc/loadavg)
$D/scripts/monitor.sh stop baseline
"
