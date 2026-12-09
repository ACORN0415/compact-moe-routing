#!/bin/bash
# usage: monitor.sh start|stop TAG — 벤치 프로세스 밖에서, GPU 컨텍스트를 만들지 않고 1초 간격으로 기록한다.
#  gpu-TAG.csv  : nvidia-smi --query-gpu (전체 GPU-Util, 메모리, 전력, pstate, 클럭)
#  pmon-TAG.log : nvidia-smi pmon -s um (프로세스별 sm%/mem%/fb MB; 이 드라이버는 G 타입의 sm% 를 '-' 로 낸다)
#  proc-TAG.csv : procmon.py (데스크톱 GPU 프로세스의 CPU%, loadavg, 컴파일 프로세스 수)
D=/home/devel/Projects/compact-moe-routing/results/rtx4090/routing-storage/recheck
M=$D/monitor; tag=$2
case $1 in
start)
  setsid nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,pstate,clocks.gr,temperature.gpu --format=csv,nounits -lms 1000 >> $M/gpu-$tag.csv 2>/dev/null & echo $! > $M/.pid-gpu-$tag
  setsid nohup nvidia-smi pmon -s um -d 1 -o DT >> $M/pmon-$tag.log 2>/dev/null & echo $! > $M/.pid-pmon-$tag
  setsid nohup python3 $D/scripts/procmon.py $M/proc-$tag.csv >/dev/null 2>&1 & echo $! > $M/.pid-proc-$tag
  ;;
stop)
  for k in gpu pmon proc; do kill $(cat $M/.pid-$k-$tag) 2>/dev/null; rm -f $M/.pid-$k-$tag; done ;;
esac
