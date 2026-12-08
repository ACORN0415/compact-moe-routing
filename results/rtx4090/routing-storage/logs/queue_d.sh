#!/bin/bash
# 24 GB라서 가능해진 추가 측정 (3080에는 없는 파일; 이름 끝에 -4090)
cd /home/devel/Projects/compact-moe-routing
R=results/rtx4090/routing-storage; B=$R/logs/bench.sh; L=results/local/rtx4090-inputs
M=experiments.compact_moe_route; MODEL=results/local/granite-input/model; TOK=$L/wikitext-tokens-3080like.pt
$B triton-model-large-4090 python -m $M.bench_triton_model $R/triton-model-large-4090.csv --model $MODEL --tokens $TOK --shapes 16x512 8x2048 32x512 16x2048 --names padded_bmm triton_gemm_only triton_checkpoint triton_mixed
$B triton-train-large-4090 python -m $M.bench_triton_train $R/triton-train-large-4090.csv --model $MODEL --tokens $TOK --shapes 3x512 4x512 6x512 8x512 4x1024 2x2048 10x512 12x512 16x512 --names grouped_mm grouped_mm_checkpointed triton_gemm_only triton_train triton_train_none
$B triton-train-padded-large-4090 python -m $M.bench_triton_train $R/triton-train-padded-large-4090.csv --model $MODEL --tokens $TOK --shapes 2x512 1x1024 4x512 8x512 --names grouped_mm padded_bmm triton_gemm_only triton_train_none
$B triton-train-alone python -m $M.bench_triton_train $R/triton-train-alone.csv --model $MODEL --tokens $TOK --rounds 5 --names triton_train --shapes 3x512 4x512 2x1024 5x512 6x512 7x512 8x512 12x512 16x512 20x512 24x512
$B triton-train-keep-alone python -m $M.bench_triton_train $R/triton-train-keep-alone.csv --model $MODEL --tokens $TOK --rounds 5 --names triton_train_none --shapes 4x512 5x512 6x512 7x512 8x512 9x512 12x512 16x512 20x512 24x512 28x512 32x512
$B triton-layer-train-qwen-padded-4090 python -m $M.bench_triton_layer_train $R/triton-layer-train-qwen-padded-4090.csv --real-granite $L/granite-real.pt --real-qwen $L/qwen-real.pt --models qwen36 --methods grouped_mm padded_bmm triton_gemm_only triton_fused triton_fused_keep_none triton_fused_keep_projected
$B triton-layer-train-qwen-12288-4090 python -m $M.bench_triton_layer_train $R/triton-layer-train-qwen-12288-4090.csv --real-granite $L/granite-real.pt --real-qwen $L/qwen-real-12288only.pt --models qwen36 --tokens 4096 12288 --methods grouped_mm padded_bmm triton_gemm_only triton_fused triton_fused_keep_none triton_fused_keep_projected
$B grouped-mm-kernel-qwen-4090 python -m $M.bench_grouped_mm_kernel $R/grouped-mm-kernel-qwen-4090.csv --route $L/qwen-route-layer19-offset64-ids.pt --hidden 2048 --out 1024 --experts 256 --tokens 16 128 512 2048 8192
echo QUEUE_D_DONE >> $R/logs/telemetry.log
