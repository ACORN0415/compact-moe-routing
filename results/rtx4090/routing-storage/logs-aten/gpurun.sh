#!/bin/bash
# usage: gpurun.sh NAME cmd...   -- runs cmd under the shared GPU lock, only when no compile is running; logs GPU-Util/loadavg before and after.
NAME=$1; shift
LOG=/home/devel/Projects/compact-moe-routing/results/rtx4090/routing-storage/logs-aten/$NAME.log
compiling() { pgrep -x 'ninja|cc1plus|nvcc|cicc|cudafe\+\+|ld|lto1' >/dev/null; }
snap() { echo "[$1 $(date '+%F %T')] loadavg: $(cut -d' ' -f1-3 /proc/loadavg) | gpu util,mem: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | compute apps: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"; }
export -f compiling snap
cd /home/devel/Projects/compact-moe-routing
: > "$LOG"
while :; do
  while compiling; do sleep 30; done
  flock -x /tmp/rtx4090-research.lock bash -c '
    if compiling; then exit 99; fi
    sleep 5
    echo "CMD: $*"; snap before; s=$(date +%s)
    "$@"; rc=$?
    snap after; echo "compile-during-run-check: $(compiling && echo COMPILING || echo none)"; echo "rc=$rc elapsed=$(( $(date +%s)-s ))s"; exit $rc' _ "$@" >> "$LOG" 2>&1
  rc=$?
  [ $rc -eq 99 ] && { sleep 20; continue; }
  break
done
echo "$NAME rc=$rc"
exit $rc
