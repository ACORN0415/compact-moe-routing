#!/bin/bash
cd /home/devel/Projects/compact-moe-routing
R=results/rtx4090/routing-storage; B=$R/logs/bench.sh; L=results/local/rtx4090-inputs
M=experiments.compact_moe_route; MODEL=results/local/granite-input/model; TOK=$L/wikitext-tokens-3080like.pt
# 56절
$B triton-model python -m $M.bench_triton_model $R/triton-model.csv --model $MODEL --tokens $TOK
$B triton-model-split python -m $M.bench_triton_model $R/triton-model-split.csv --model $MODEL --tokens $TOK --split
# 62절 forward
$B triton-model-padded python -m $M.bench_triton_model $R/triton-model-padded.csv --model $MODEL --tokens $TOK --names padded_bmm triton_gemm_only triton_checkpoint
# 60절 전체 모드, 체크포인팅 대조군; 58절; 62절 학습
$B triton-train-frontier python -m $M.bench_triton_train $R/triton-train-frontier.csv --model $MODEL --tokens $TOK --shapes 1x128 1x512 2x512 1x1024 --names grouped_mm triton_gemm_only triton_train_projected triton_train triton_train_output triton_train_none
$B triton-train-checkpointed python -m $M.bench_triton_train $R/triton-train-checkpointed.csv --model $MODEL --tokens $TOK --shapes 1x128 1x512 2x512 --names grouped_mm grouped_mm_checkpointed triton_train_none
$B triton-train python -m $M.bench_triton_train $R/triton-train.csv --model $MODEL --tokens $TOK
$B triton-train-padded python -m $M.bench_triton_train $R/triton-train-padded.csv --model $MODEL --tokens $TOK --shapes 1x128 1x512 --names grouped_mm padded_bmm triton_gemm_only triton_train_none
# 61절
$B grouped-mm-kernel python -m $M.bench_grouped_mm_kernel $R/grouped-mm-kernel.csv --route $L/granite-route-dev2048-layer0-ids.pt
# 63절
$B triton-layer-train python -m $M.bench_triton_layer_train $R/triton-layer-train.csv --real-granite $L/granite-real.pt --real-qwen $L/qwen-real.pt --models granite --methods grouped_mm padded_bmm triton_gemm_only triton_fused triton_fused_keep_none
$B triton-layer-train-qwen python -m $M.bench_triton_layer_train $R/triton-layer-train-qwen.csv --real-granite $L/granite-real.pt --real-qwen $L/qwen-real.pt --models qwen36 --methods grouped_mm triton_gemm_only triton_fused triton_fused_keep_none
$B triton-layer-train-projected-granite python -m $M.bench_triton_layer_train $R/triton-layer-train-projected-granite.csv --real-granite $L/granite-real.pt --real-qwen $L/qwen-real.pt --models granite --methods grouped_mm triton_gemm_only triton_fused triton_fused_keep_projected
$B triton-layer-train-projected-qwen36 python -m $M.bench_triton_layer_train $R/triton-layer-train-projected-qwen36.csv --real-granite $L/granite-real.pt --real-qwen $L/qwen-real.pt --models qwen36 --methods grouped_mm triton_gemm_only triton_fused triton_fused_keep_projected
# 59절
$B triton-finetune python -m $M.bench_triton_finetune $R/triton-finetune.csv --model $MODEL --tokens $TOK --lr 3e-5
$B triton-finetune-long-seed0 python -m $M.bench_triton_finetune $R/triton-finetune-long-seed0.csv --model $MODEL --tokens $TOK --lr 3e-5 --steps 1500 --eval-every 250 --seed 0 --triton triton_train_none
$B triton-finetune-long-seed1 python -m $M.bench_triton_finetune $R/triton-finetune-long-seed1.csv --model $MODEL --tokens $TOK --lr 3e-5 --steps 1500 --eval-every 250 --seed 1 --triton triton_train_none
$B triton-finetune-lr1e-4 python -m $M.bench_triton_finetune $R/triton-finetune-lr1e-4.csv --model $MODEL --tokens $TOK --lr 1e-4
$B triton-finetune-lr3e-4 python -m $M.bench_triton_finetune $R/triton-finetune-lr3e-4.csv --model $MODEL --tokens $TOK --lr 3e-4
echo QUEUE_A_DONE >> $R/logs/telemetry.log
