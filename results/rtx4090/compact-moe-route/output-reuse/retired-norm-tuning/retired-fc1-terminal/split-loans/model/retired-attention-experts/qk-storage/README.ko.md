# OLMoE의 동일 커널 대조와 Q/K 정규화 저장 공간

RTX 4090에서 실제 OLMoE FP16 2,048토큰 프리필을 두 WikiText 구간에서 실행했다. 같은 두 토큰 묶음의 처리 시간을 비교하고, 별도 프로세스에서 가중치 로드 전부터 PyTorch native allocator에 상한을 적용했다. 앞선 대조에서 기본 어텐션을 쓴 전체 모델은 13,698 MiB에서 그래프를 만들고 정확한 결과를 재생했다. 재생 중 예약 피크는 13,696 MiB였다. [기본 상한 원본](../process-cap/raw.csv)

## 같은 토큰 묶음에서 버퍼 배치 변경

첫 대조는 1,024토큰씩 두 묶음, M16과 동일한 FC1·FC2·병합 커널 구성 및 라우팅 맵을 사용했다. 기존 두 텐서를 빌리면 전문가 전용 할당이 **16,810,496 → 33,280 B**로 줄었다. 양쪽의 전체 eager 할당 피크는 14,191,924,736 B, 예약 피크는 14,338,228,224 B였다. CUDA Graph의 생성과 재생에서도 두 경로의 할당·예약 피크가 각각 같았다. 비교에 포함된 모든 로짓과 KV 지문은 비트 일치했다. [새 분할 버퍼 원본](stock-hidden2_attention_fresh-vs-hidden2_attention_reuse.csv)

| 기준 → 두 텐서 재사용 | 쌍별 지연 감소 중앙값 | 개선 쌍 | 기준 반복의 절대 차이 중앙값 | 레이어당 병합 호출 |
|---|---:|---:|---:|---:|
| 같은 모양의 새 분할 버퍼 | −1.37 ms (−1.63%) | 6/24 | 1.93 ms | 10 → 10 |
| 기존 텐서를 해제한 뒤 새 연속 버퍼 할당 | −0.92 ms (−1.13%) | 8/24 | 1.54 ms | 8 → 10 |

같은 커널 구성을 쓴 대조에서 재사용 경로의 시간 중앙값은 소폭 길었고 그 차이는 기준 재실행의 절대 차이 중앙값보다 작았다. 표의 두 번째 기준은 FC2 출력 배치가 달라 병합을 10회 대신 8회 호출한다. 이전의 [18.29% 단축](../paired.csv)은 8.5 MiB에서 세 묶음이 필요했던 일정과 두 묶음 일정을 비교한 값이다. [쌍별 요약](paired.csv) · [새 연속 버퍼 원본](stock-hidden2_attention_release-vs-hidden2_attention_reuse.csv)

## 정규화 저장 공간과 그래프 생성 상한

K의 FP32 임시 공간을 줄이는 방식과 K 또는 Q·K 정규화의 전용 출력·제자리 쓰기 방식을 비교했다. 상한을 적용하기 전 다섯 설정에서 실제 각 16개 K 또는 32개 Q·K 투영의 정규화 결과와 두 입력의 마지막 로짓·KV를 비트 단위로 확인했다. [정확성 원본](audits.csv)

| 프로세스 상한 | Q/K 변경 5종 × 일정 3종의 그래프 생성 | K 정규화에서 실패 | RoPE에서 실패 |
|---|---:|---:|---:|
| 13,686 MiB | 0/15 | 3 | 12 |
| 13,696 MiB | 0/15 | 3 | 12 |
| 13,698 MiB | 0/15 | 3 | 12 |

각 상한에서 compact K 방식은 캐스트와 가중치 곱을 포함하는 줄에서 실패했다. CUDA 커널을 쓰는 네 방식은 RoPE의 `rotate_half` 또는 회전 결과를 곱하고 더하는 줄에서 실패했다. 수정하지 않은 Q/K에 레이어별 라우팅 맵 할당만 적용한 두 경로는 13,696 MiB에서 모두 기존 K RMS의 FP32 제곱에서 실패했다. 기본 경로가 통과한 상한에서도 Q/K 변경 경로는 그래프를 생성할 수 없었다. [실행 상태](status.csv) · [실패 지점](failure-frames.csv) · [스택 원본](failure-tracebacks.txt.gz)

기존 K RMS 제곱의 논리 텐서는 2,048 × 2,048개의 FP32 원소로 16 MiB다. Q/K 변경 후 오류에 나온 20 MiB는 PyTorch가 CUDA에 요청한 예약 세그먼트 크기다. 실패 줄에는 4 MiB 또는 8 MiB를 요청할 수 있는 연산이 여럿 있어 스택으로는 개별 연산의 요청을 구분할 수 없다. [실험 PyTorch 리비전의 allocator 구현](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/c10/cuda/CUDACachingAllocator.cpp#L1813-L1819)

## 재현

[기본 실험의 패치 두 개와 공통 옵션](../README.ko.md#granite-두-체크포인트의-정확성과-독립-메모리-상한)에 [추가 패치](experiment.patch)를 이어 적용한다. CUDA 12.6에서 `nvcc -O3 -arch=sm_89 --fmad=false -shared -Xcompiler=-fPIC experiments/compact_moe_route/exact_prefill_norm.cu -o exact_prefill_norm.so`로 라이브러리를 빌드한다. `PYTORCH_ALLOC_CONF=backend:native`를 사용한다.

- 시간 대조는 PyTorch 기본 정규화로 `--pair hidden2_attention_fresh hidden2_attention_reuse --paired-blocks 12 --paired-burst 2`를 실행한다. 두 번째 대조는 `fresh`를 `release`로 바꾼다.
- 정확성 감사에는 `--only hidden2_attention_reuse --audit-qk-norm --qk-norm MODE`와 `--samples 1 --replays 1`을 사용한다. `MODE`는 `k-compact`, `k-out`, `k-inplace`, `qk-out`, `qk-inplace`다. `k-compact` 외에는 `--exact-qk-norm-library exact_prefill_norm.so`도 지정한다.
- 상한 대조는 감사 옵션을 빼고 `--process-cap-mib CAP --oracle ../process-cap/olmoe-2048-oracle.json`을 데이터 경로에 맞게 지정한다. 비교할 일정은 `hidden2_attention_reuse`, `hidden2_attention_release`, `external3`다. 라우팅 맵 대조는 기본 정규화에서 `--layer-route-maps`를 사용한다.
