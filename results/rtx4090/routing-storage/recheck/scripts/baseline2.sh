#!/bin/bash
# 기저 프로필 2: 잠금 아래에서 연속 프로브(쉬지 않음) 400초 — VUNexHub 의 5분 주기(메모리 증가 → 유지 → 해제)를 한 번 이상 덮는다.
# (probe.py 를 --interval 0.1 로 돌린 첫 기저 프로브는 프로브 자신의 휴면 뒤 깨어나는 지연이 섞여 교란 판정에 쓸 수 없었다.)
D=/home/devel/Projects/compact-moe-routing/results/rtx4090/routing-storage/recheck
flock -x /tmp/rtx4090-research.lock bash -c "
echo probe2_start \$(date '+%F %T') load=\$(cut -d' ' -f1-3 /proc/loadavg)
/home/devel/Projects/cmr-venv/bin/python $D/scripts/probe.py $D/monitor/probe-baseline2.csv --seconds 400 --interval 0
echo probe2_end \$(date '+%F %T') load=\$(cut -d' ' -f1-3 /proc/loadavg)"
