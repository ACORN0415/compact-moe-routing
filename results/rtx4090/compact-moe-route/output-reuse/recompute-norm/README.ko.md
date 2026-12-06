# 전체 라우터를 유지하는 묶음별 RMSNorm 재계산

전체 프롬프트를 한 번 정규화해 원래 크기의 라우터를 실행하고 ID·확률을 보존한다. 그 뒤 전체 정규화 텐서를 놓아준다. 각 FC1 앞에서는 아직 쓰지 않은 해당 묶음의 residual에만 원래 RMSNorm을 다시 적용한다. FC2와 병합에는 다시 계산한 정규화 값이 필요하지 않다. RTX 4090의 세 FP16 체크포인트에서 2,048토큰 WikiText-2 프리필로 이 경로를 확인했다.

계획은 전체 정규화 텐서 크기에서 묶음 하나의 정규화 출력 크기를 뺀 용량을 외부 작업 공간에 추가한다. FC1·FC2 버퍼와 정규화 출력은 동시에 있다고 계산하며, 프레임워크의 FP32 임시값과 실제 전체 피크는 PyTorch 할당기로 따로 측정한다. 표는 각각 개발 입력 168960에서 가장 빠른 크기를 고른 뒤 검증 입력 238592에 적용한 결과다.

| 모델 | 누적 RMSNorm | 재계산 | 누적 → 재계산 전체 프리필 | Eager 추가 피크 감소 |
|---|---:|---:|---:|---:|
| Granite 3.0 1B | 512 | 512 | 35.766 → 34.779 ms | 4 MiB |
| Granite 3.1 3B | 544 | 568 | 72.529 → 74.809 ms | 4.25 MiB |
| OLMoE-1B-7B | 512 | 568 | 121.435 → 125.121 ms | 8 MiB |

이 초기 비교에서는 재계산 경로가 라우터 뒤에 외부 버퍼를 할당하고 매 레이어 후 반환했다. 누적 경로는 외부 버퍼를 attention과 전체 정규화 동안에도 유지했다. 따라서 표의 피크 차이에는 작업 공간을 할당하는 시점도 반영된다. 레이어별로 같은 시점에 할당하는 대조에서는 Granite 3.0의 512 묶음 두 경로 모두 eager 추가 피크가 29,934,080 B였다. 모든 경로는 A→B→A Graph 재실행에서 마지막 위치 logits와 전체 KV가 대조와 비트 단위로 일치했다.

RMSNorm 재계산은 학습에서도 쓰인다. MegaScale-MoE는 역전파에서 grouped GEMM의 입력을 복원했다. 이 실험은 순전파에서 원래 라우터를 보존하면서 FC2 패널에 사용할 수 있는 작업 공간을 늘렸다. [MegaScale-MoE §4.1](https://arxiv.org/html/2505.11432v2#S4.SS1)

`8b85f9a`에서 `git apply --unidiff-zero experiment.patch` 후 `bench_retired_norm_model`을 실행한다. OLMoE는 `--budget 8.5 --sweep-chunks 512 528 540 --external-chunks 480`, Granite 두 모델은 `--budget 4.5 --sweep-chunks 512 544 568 --external-chunks 456`을 사용했다. 공통 인수는 `--tiled-route --donation-inplace --donation-panels 128 256 512 --renorm-chunks 384 448 512 544 568 640 --samples 5 --replays 2 --offsets 168960 238592`이다.
