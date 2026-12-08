#!/bin/bash
# Sequential 4090 re-measurement of the ATen sections. Each step runs under the shared GPU lock via gpurun.sh.
S=/tmp/claude-1000/-home-devel/7ca5394a-f608-4b4b-9034-ec1ae0c076f4/scratchpad
PY=/home/devel/Projects/pytorch-aten/.venv/bin/python
cd /home/devel/Projects/compact-moe-routing; export PYTHONPATH=/home/devel/Projects/compact-moe-routing
L=results/local/rtx4090-inputs
O=results/rtx4090/routing-storage
G="--granite $L/granite-route.pt --qwen $L/qwen-trace-download/qwen36.jsonl"
REAL="--real-granite $L/granite-real.pt --real-qwen $L/qwen-real.pt"
MT="--model results/local/granite-input/model --tokens $L/wikitext-tokens-3080like.pt"
LAYER="$PY -m experiments.compact_moe_route.bench_aten_layer"
run() { n=$1; shift; [ -n "$ONLY" ] && [[ ! " $ONLY " =~ " $n " ]] && return; [ -z "$ONLY" ] && [ -s "$O/$n.csv" ] && { echo "skip $n (exists)"; return; }; $S/gpurun.sh "$n" "$@"; }
# 43 + large batches of 46 (random weights), corrected baseline of 51
run aten-layer-nosync $LAYER $O/aten-layer-nosync.csv $G --large-tokens 98304 131072 262144
# 46 real weights (51 baseline)
run aten-layer-real-nosync $LAYER $O/aten-layer-real-nosync.csv $G $REAL
# 47 routing vs reduction (needs a build without _moe_map_combine: attribute removed by wrapper)
run aten-layer-split $PY $S/no_map_combine.py $O/aten-layer-split.csv $G $REAL --split
# 48 map combine
run aten-layer-map-combine $LAYER $O/aten-layer-map-combine.csv $G $REAL --split
run aten-layer-map-combine-large $LAYER $O/aten-layer-map-combine-large.csv $G --split --large-tokens 98304 131072 262144
# 49 partition, 50 decode sizes (51 baseline)
run aten-layer-partition-nosync $LAYER $O/aten-layer-partition-nosync.csv $G $REAL --split partition
run aten-layer-decode-nosync $LAYER $O/aten-layer-decode-nosync.csv $G $REAL --split partition --truncate 1 16 128 --repeats 20
# 54
run aten-layer-vs-transformers $LAYER $O/aten-layer-vs-transformers.csv $G $REAL --split transformers
run aten-layer-vs-transformers-decode $LAYER $O/aten-layer-vs-transformers-decode.csv $G $REAL --split transformers --truncate 1 16 128 --repeats 20
# 52
run aten-layer-backward $PY -m experiments.compact_moe_route.bench_aten_backward $O/aten-layer-backward.csv $REAL
run aten-layer-backward-12288 $PY -m experiments.compact_moe_route.bench_aten_backward $O/aten-layer-backward-12288.csv $REAL --max-tokens 12288 --rounds 11
run aten-segments-stress $PY -m experiments.compact_moe_route.check_aten_segments $O/aten-segments-stress.csv
# 53
run aten-model $PY $S/model_names.py eager,grouped_mm,moe_checkpoint $O/aten-model.csv $MT
run aten-model-batched $PY -m experiments.compact_moe_route.bench_aten_model $O/aten-model-batched.csv $MT
run aten-model-split $PY -m experiments.compact_moe_route.bench_aten_model $O/aten-model-split.csv $MT --split
run aten-model-train $PY $S/model_names.py eager,grouped_mm,moe_checkpoint $O/aten-model-train.csv $MT --train
run aten-model-generate $PY -m experiments.compact_moe_route.bench_aten_model $O/aten-model-generate.csv $MT --generate 64 --rounds 11
# 55, 57
run aten-train-capacity $PY -m experiments.compact_moe_route.bench_aten_train_capacity $O/aten-train-capacity.csv $MT --shapes 1x128 1x256 1x512 2x512 1x1024 3x512 4x512 6x512 8x512
run aten-fp32-reference $PY -m experiments.compact_moe_route.bench_aten_fp32_reference $O/aten-fp32-reference.csv $MT
# new on the 4090: large batches with larger expert shapes, one process per size (an OOM loses only that size)
for t in 98304 131072 262144; do
  run aten-layer-large-h1024-$t $LAYER $O/aten-layer-large-h1024-$t.csv $G --only-large --large-tokens $t --large-shape 1024 256
done
for t in 98304 131072; do
  run aten-layer-large-h2048-$t $LAYER $O/aten-layer-large-h2048-$t.csv $G --only-large --large-tokens $t --large-shape 2048 512
done
echo QUEUE DONE
