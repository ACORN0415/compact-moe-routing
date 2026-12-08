#!/bin/bash
# 초기 혼합 폭 실험 (results/rtx3080/compact-moe-route 의 compact/mixed route)
cd /home/devel/Projects/compact-moe-routing
R=results/rtx4090/routing-storage; B=$R/logs/bench.sh; L=results/local/rtx4090-inputs; O=results/rtx4090/compact-moe-route
export PYTHONPATH=.
for seed in 1 2 3; do
  $B compact-route-$seed python experiments/compact_moe_route/bench.py $L/granite-route.pt $O/compact-route-$seed.csv --seed $seed --check-boundaries
  $B mixed-route-$seed python experiments/compact_moe_route/bench.py $L/granite-route.pt $O/mixed-route-$seed.csv --seed $seed --layouts mixed --check-boundaries
done
/home/devel/Projects/cmr-venv/bin/python experiments/compact_moe_route/summarize.py $L/granite-route.pt $O/compact-route-{1,2,3}.csv > $O/compact-summary.txt 2> $R/logs/compact-summary.err
/home/devel/Projects/cmr-venv/bin/python experiments/compact_moe_route/summarize.py $L/granite-route.pt $O/mixed-route-{1,2,3}.csv > $O/mixed-summary.txt 2> $R/logs/mixed-summary.err
echo QUEUE_C_DONE >> $R/logs/telemetry.log
