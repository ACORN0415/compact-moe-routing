#!/bin/bash
# usage: bench.sh NAME cmd...  — 컴파일 프로세스가 없을 때까지(최대 2시간) 기다린 뒤 run.sh 로 실행한다.
cd /home/devel/Projects/compact-moe-routing
D=results/rtx4090/routing-storage/logs
name=$1
start=$(date +%s)
while [ "$(pgrep -c -x 'ninja|cc1plus|nvcc|cicc')" != 0 ]; do
  if [ $(( $(date +%s) - start )) -gt 7200 ]; then echo "$name waited 2h for compilers; running under load" >> $D/telemetry.log; break; fi
  sleep 20
done
waited=$(( $(date +%s) - start ))
[ $waited -gt 30 ] && echo "$name waited ${waited}s for compilers" >> $D/telemetry.log
exec $D/run.sh "$@"
