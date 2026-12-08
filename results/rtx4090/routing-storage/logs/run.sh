#!/bin/bash
# usage: run.sh NAME cmd...   — GPU 잠금 아래에서 실행하고 직전·직후 GPU-Util/loadavg/컴파일 프로세스 수를 로그로 남긴다.
name=$1; shift
cd /home/devel/Projects/compact-moe-routing
D=results/rtx4090/routing-storage/logs
export PATH=/home/devel/Projects/cmr-venv/bin:$PATH
snap() { echo "[$1 $(date '+%F %T')] loadavg=$(cut -d' ' -f1-3 /proc/loadavg) gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader | tr -d '\n') compilers=$(pgrep -c 'ninja|cc1plus|nvcc|cicc') compute_apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"; }
flock -x /tmp/rtx4090-research.lock bash -c "
$(declare -f snap)
snap before >> $D/telemetry.log.tmp.$name
\"\$@\"
rc=\$?
snap after >> $D/telemetry.log.tmp.$name
exit \$rc" _ "$@" > $D/$name.log 2>&1
rc=$?
sed "s/^/$name rc=$rc /" $D/telemetry.log.tmp.$name >> $D/telemetry.log; rm -f $D/telemetry.log.tmp.$name
exit $rc
