#!/bin/bash
# usage: rrun.sh RUN NAME ENV(cmr|aten) [--stdout-csv FILE] cmd...
# 컴파일이 없을 때까지 기다린 뒤 GPU 잠금 아래에서: 스냅숏, 프로브 6초, 벤치(표준출력 행마다 시각), 프로브 6초, 스냅숏.
# 실행 중 컴파일 프로세스가 감시 기록(proc-RUN.csv)에 보이면 그 결과를 *.compiled-N 으로 옮기고 다시 잰다(최대 3회).
run=$1; name=$2; envn=$3; shift 3
D=/home/devel/Projects/compact-moe-routing/results/rtx4090/routing-storage/recheck
ROOT=/home/devel/Projects/compact-moe-routing
csvout=""; if [ "$1" = "--stdout-csv" ]; then csvout=$2; shift 2; fi
if [ $envn = aten ]; then PYBIN=/home/devel/Projects/pytorch-aten/.venv/bin; else PYBIN=/home/devel/Projects/cmr-venv/bin; fi
PROBE=/home/devel/Projects/cmr-venv/bin/python
LOG=$D/logs/$run-$name.log; TEL=$D/logs/telemetry-$run.log
compiling() { pgrep -x 'ninja|cc1plus|nvcc|cicc|cudafe\+\+|ld|lto1' >/dev/null; }
snap() { echo "$name [$1 $(date '+%F %T') epoch=$(date +%s)] loadavg=$(cut -d' ' -f1-3 /proc/loadavg) gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader | tr -d '\n') compilers=$(pgrep -c -x 'ninja|cc1plus|nvcc|cicc|cudafe\+\+|ld|lto1') apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"; }
stamp() { while IFS= read -r l; do printf '%s %s\n' "$(date '+%T')" "$l"; done; }
export -f compiling snap stamp; export name PYBIN PROBE D ROOT csvout run
cd $ROOT; export PYTHONPATH=$ROOT PYTHONUNBUFFERED=1 PATH=$PYBIN:$PATH
for attempt in 1 2 3; do
  w=$(date +%s); while compiling; do sleep 20; done
  flock -x /tmp/rtx4090-research.lock bash -c '
    if compiling; then exit 99; fi
    echo "CMD: $*"
    snap before | tee -a '$TEL'
    $PROBE $D/scripts/probe.py $D/monitor/probe-$run.csv --seconds 6 --interval 0
    echo "BENCH_START $(date "+%F %T") epoch=$(date +%s)" | tee -a '$TEL'.times.$name
    if [ -n "$csvout" ]; then "$@" > "$csvout"; rc=$?; else "$@" 2>&1 | stamp; rc=${PIPESTATUS[0]}; fi
    echo "BENCH_END $(date "+%F %T") epoch=$(date +%s) rc=$rc" | tee -a '$TEL'.times.$name
    $PROBE $D/scripts/probe.py $D/monitor/probe-$run.csv --seconds 6 --interval 0
    snap after | tee -a '$TEL'
    exit $rc' _ "$@" >> $LOG 2>&1
  rc=$?
  [ $rc -eq 99 ] && { sleep 20; continue; }
  s=$(grep -o 'BENCH_START.*epoch=[0-9]*' $TEL.times.$name | tail -1 | sed 's/.*epoch=//'); e=$(grep -o 'BENCH_END.*epoch=[0-9]*' $TEL.times.$name | tail -1 | sed 's/.*epoch=//')
  comp=$(awk -F, -v s=$s -v e=$e 'NR>1 && $2>=s && $2<=e+1 && $4>m {m=$4} END{print m+0}' $D/monitor/proc-$run.csv)
  echo "$name attempt=$attempt rc=$rc start=$s end=$e max_compilers_during=$comp" >> $TEL
  cat $TEL.times.$name >> $TEL; rm -f $TEL.times.$name
  if [ "$comp" != 0 ] && [ $attempt -lt 3 ]; then
    echo "$name COMPILE_DURING_RUN attempt=$attempt -> 다시 잰다" >> $TEL
    for f in $D/$run/$name.csv; do [ -f $f ] && mv $f $f.compiled-$attempt; done
    mv $LOG $LOG.compiled-$attempt; continue
  fi
  break
done
exit $rc
