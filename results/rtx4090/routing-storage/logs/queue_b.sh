#!/bin/bash
cd /home/devel/Projects/compact-moe-routing
R=results/rtx4090/routing-storage; B=$R/logs/bench.sh; L=results/local/rtx4090-inputs
M=experiments.compact_moe_route; G=$L/granite-route.pt; Q=$L/qwen-trace-download/qwen36.jsonl; J=$L/jetmoe-route.pt
# 44절
$B segmented-checkpoints python -m $M.bench_segmented_checkpoints $R/segmented-checkpoints.csv --granite $G --qwen $Q --rounds 31 --repeats 4
$B segmented-checkpoints-density python -m $M.bench_segmented_checkpoints $R/segmented-checkpoints-density.csv --granite $G --qwen $Q --only _131072
$B segmented-backward python -m $M.bench_segmented_backward $R/segmented-backward.csv --granite $G --qwen $Q
$B segmented-window-sweep-top32 python -m $M.bench_segmented_window_sweep $R/segmented-window-sweep-top32.csv --top-k 32
$B segmented-window-sweep-top8 python -m $M.bench_segmented_window_sweep $R/segmented-window-sweep-top8.csv --top-k 8
$B segmented-window-sweep-top2-e8 python -m $M.bench_segmented_window_sweep $R/segmented-window-sweep-top2-e8.csv --top-k 2 --experts 8 --windows 256 512 1024 2048 4096 8192 16384
$B segmented-window-sweep-top2-e64 python -m $M.bench_segmented_window_sweep $R/segmented-window-sweep-top2-e64.csv --top-k 2 --experts 64 --windows 256 512 1024 2048 4096 8192 16384
$B segmented-window-maps-top2 python -m $M.bench_segmented_window_maps $R/segmented-window-maps-top2.csv
$B segmented-jetmoe-windows python -m $M.bench_segmented_jetmoe_windows $R/segmented-jetmoe-windows.csv --jetmoe $J
$B segmented-repeat python -m $M.check_segmented_repeat $R/segmented-repeat.csv --qwen $Q
# 40절: CSV 는 stdout, 텔레메트리는 2초 간격
$B prob-order-timing bash -c "nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.decoder,memory.used --format=csv -l 2 > $R/prob-order-telemetry.csv & S=\$!; python -m $M.bench_prob_order $Q $G --jetmoe $J > $R/prob-order-timing.csv; rc=\$?; kill \$S; exit \$rc"
# 45절(덤)
$B segmented-full-layer python -m $M.bench_segmented_full_layer $R/segmented-full-layer.csv --granite $G --weights $L/granite-real.pt
echo QUEUE_B_DONE >> $R/logs/telemetry.log
