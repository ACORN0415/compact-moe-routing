#!/bin/bash
# 2,048토큰 병합 비율이 3080과 달라져서 추가: 층 전체(27·37절)와 40절 반복
cd /home/devel/Projects/compact-moe-routing
R=results/rtx4090/routing-storage; B=$R/logs/bench.sh; L=results/local/rtx4090-inputs
M=experiments.compact_moe_route; G=$L/granite-route.pt; Q=$L/qwen-trace-download/qwen36.jsonl; J=$L/jetmoe-route.pt
MODEL=results/local/granite-input/model; C=results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet
$B full-layer-routes bash -c "python -m $M.bench_full_layer $MODEL $C > $R/full-layer-routes.csv"
$B full-layer-qwen bash -c "python -m $M.bench_full_layer --qwen-trace $Q --qwen-weights $L/qwen36-layer19 --qwen-offsets 64 800 --tokens 512 2048 12288 > $R/full-layer-qwen.csv"
$B prob-order-timing-repeat-4090 bash -c "python -m $M.bench_prob_order $Q $G --jetmoe $J > $R/prob-order-timing-repeat-4090.csv"
echo QUEUE_E_DONE >> $R/logs/telemetry.log
