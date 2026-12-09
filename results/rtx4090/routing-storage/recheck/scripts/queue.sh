#!/bin/bash
# usage: queue.sh RUN(run1|run2) [PART...]  PART: triton aten extra. 원래 명령(logs/queue_a.sh, queue_b.sh, logs-aten/queue.sh)과 같은 인자.
run=$1; shift; parts="${*:-triton aten extra}"
ROOT=/home/devel/Projects/compact-moe-routing; cd $ROOT
D=$ROOT/results/rtx4090/routing-storage/recheck; O=results/rtx4090/routing-storage/recheck/$run
X=$D/scripts/rrun.sh; L=results/local/rtx4090-inputs; A=results/rtx4090/routing-storage/logs-aten
M=experiments.compact_moe_route; MODEL=results/local/granite-input/model; TOK=$L/wikitext-tokens-3080like.pt
G=$L/granite-route.pt; Q=$L/qwen-trace-download/qwen36.jsonl; J=$L/jetmoe-route.pt
GA="--granite $G --qwen $Q"; REAL="--real-granite $L/granite-real.pt --real-qwen $L/qwen-real.pt"; MT="--model $MODEL --tokens $TOK"
$D/scripts/monitor.sh start $run; sleep 2
r() { n=$1; [ -s $O/$n.csv ] && { echo "skip $n"; return; }; $X $run "$@"; echo "$n rc=$? $(date '+%T')"; }
for part in $parts; do case $part in
triton)
  r triton-model cmr python -m $M.bench_triton_model $O/triton-model.csv $MT
  r triton-model-padded cmr python -m $M.bench_triton_model $O/triton-model-padded.csv $MT --names padded_bmm triton_gemm_only triton_checkpoint
  r triton-train-frontier cmr python -m $M.bench_triton_train $O/triton-train-frontier.csv $MT --shapes 1x128 1x512 2x512 1x1024 --names grouped_mm triton_gemm_only triton_train_projected triton_train triton_train_output triton_train_none
  r triton-train-checkpointed cmr python -m $M.bench_triton_train $O/triton-train-checkpointed.csv $MT --shapes 1x128 1x512 2x512 --names grouped_mm grouped_mm_checkpointed triton_train_none
  r triton-train cmr python -m $M.bench_triton_train $O/triton-train.csv $MT
  r triton-train-padded cmr python -m $M.bench_triton_train $O/triton-train-padded.csv $MT --shapes 1x128 1x512 --names grouped_mm padded_bmm triton_gemm_only triton_train_none
  r grouped-mm-kernel cmr python -m $M.bench_grouped_mm_kernel $O/grouped-mm-kernel.csv --route $L/granite-route-dev2048-layer0-ids.pt
  r triton-layer-train cmr python -m $M.bench_triton_layer_train $O/triton-layer-train.csv $REAL --models granite --methods grouped_mm padded_bmm triton_gemm_only triton_fused triton_fused_keep_none
  r triton-layer-train-qwen cmr python -m $M.bench_triton_layer_train $O/triton-layer-train-qwen.csv $REAL --models qwen36 --methods grouped_mm triton_gemm_only triton_fused triton_fused_keep_none
  ;;
aten)
  r aten-layer-vs-transformers aten python -m $M.bench_aten_layer $O/aten-layer-vs-transformers.csv $GA $REAL --split transformers
  r aten-model aten python $A/model_names.py eager,grouped_mm,moe_checkpoint $O/aten-model.csv $MT
  r aten-model-train aten python $A/model_names.py eager,grouped_mm,moe_checkpoint $O/aten-model-train.csv $MT --train
  r aten-model-generate aten python -m $M.bench_aten_model $O/aten-model-generate.csv $MT --generate 64 --rounds 11
  r aten-model-batched aten python -m $M.bench_aten_model $O/aten-model-batched.csv $MT
  r aten-layer-real-nosync aten python -m $M.bench_aten_layer $O/aten-layer-real-nosync.csv $GA $REAL
  ;;
extra)
  [ -s $O/prob-order-timing.csv ] || { $X $run prob-order-timing cmr --stdout-csv $O/prob-order-timing.csv python -m $M.bench_prob_order $Q $G --jetmoe $J; echo "prob-order-timing rc=$?"; }
  r triton-layer-train-projected-qwen36 cmr python -m $M.bench_triton_layer_train $O/triton-layer-train-projected-qwen36.csv $REAL --models qwen36 --methods grouped_mm triton_gemm_only triton_fused triton_fused_keep_projected
  r segmented-jetmoe-windows cmr python -m $M.bench_segmented_jetmoe_windows $O/segmented-jetmoe-windows.csv --jetmoe $J
  r segmented-checkpoints cmr python -m $M.bench_segmented_checkpoints $O/segmented-checkpoints.csv --granite $G --qwen $Q --rounds 31 --repeats 4
  ;;
esac; done
sleep 2; $D/scripts/monitor.sh stop $run
echo QUEUE_${run}_DONE $(date '+%F %T')
