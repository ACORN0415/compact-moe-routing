#!/bin/bash
# 기저 프로필 3 (다른 에이전트 작업이 없는 상태): 잠금 아래에서 유휴 300초(감시만) + 연속 프로브 330초.
D=/home/devel/Projects/compact-moe-routing/results/rtx4090/routing-storage/recheck
flock -x /tmp/rtx4090-research.lock bash -c "
$D/scripts/monitor.sh start baseline3
echo idle3_start \$(date '+%F %T') load=\$(cut -d' ' -f1-3 /proc/loadavg)
sleep 300
echo probe3_start \$(date '+%F %T') load=\$(cut -d' ' -f1-3 /proc/loadavg)
/home/devel/Projects/cmr-venv/bin/python $D/scripts/probe.py $D/monitor/probe-baseline3.csv --seconds 330 --interval 0
echo probe3_end \$(date '+%F %T') load=\$(cut -d' ' -f1-3 /proc/loadavg)
$D/scripts/monitor.sh stop baseline3"
