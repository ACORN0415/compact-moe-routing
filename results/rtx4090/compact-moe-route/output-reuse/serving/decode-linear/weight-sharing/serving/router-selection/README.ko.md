# 요청별 FP16 투영을 유지하고 라우터 선택을 묶는 디코드

KV 길이가 서로 다른 요청들이 함께 디코드할 때, 각 라우터의 `[1,H]` FP16 선형 투영은 원래 호출을 사용한다. `[B,E]`로 모은 점수에 top-k와 확률 계산을 한 번씩 적용한 뒤 기존 슬롯 전문가 커널에 전달한다. Granite는 FP32로 승격하고 top-k를 고른 뒤 선택된 값에만 softmax를 사용한다. OLMoE는 모든 전문가의 점수에 FP32 softmax를 적용한 뒤 top-k를 고른다. Q/K/V/O, 어휘층, 전문가 FC1·FC2와 병합, 토큰의 top-k 슬롯 순서 및 FP16 저장 경계는 고정했다.

실행 순서의 효과를 분리하기 위해 세 경로를 캡처했다. 원래 경로, 모든 singleton 투영을 먼저 수행해 점수를 모으고 각 행의 선택을 따로 실행하는 순서 대조, 점수의 선택까지 함께 계산하는 경로다. 원래 Graph를 재사용하는 A/A도 두 오프셋·두 제출 순서에서 교차했다.

| RTX 4090 · 서빙 조건 | 두 번째 디코드 토큰 단축 · 선택을 묶음 | 순서 대조 / 동일 Graph A/A | 새 요청 TTFT 단축 | 네이티브 예약 피크 |
|---|---:|---:|---:|---:|
| Granite 3.0 Conversation · 8요청 · 전체 SM | +3.205 ms · 35/40 | +0.223 / −0.006 ms | −0.350 ms | 3,454 MiB |
| Granite 3.1 ToolAgent · 8요청 · 전체 SM | +3.012 ms · 27/40 | +0.370 / +0.233 ms | −2.643 ms | 7,574 MiB |
| OLMoE ToolAgent · 6요청 · 디코드 32 SM | −3.360 ms · 18/40 | −0.704 / −0.871 ms | −5.091 ms | 15,186 MiB |

양수는 CPU에 앞서 도착했음을 뜻한다. 양쪽의 설정 상한은 표의 순서로 3,508, 7,706, 15,186 MiB였다. 원본에는 첫 번째 디코드 토큰, GPU 완료와 최대 토큰 간격도 기록했다. 각 서빙 조건의 NVML은 한 프로세스에 들어 있는 네 대조 경로를 통째로 관측했다. 캡처와 재생의 PyTorch 예약 피크는 같은 조건에서 같았다. [대응 차이](pairs.csv) · [중앙값과 개선 횟수](summary.csv) · [네이티브 예약·프로세스 피크](memory.csv) · [NVML 샘플](nvml-samples.csv.gz)

OLMoE에서 선택을 묶은 경로는 원래 순서보다 3.36 ms 늦고, 같은 원래 Graph를 다른 순서에 재생한 A/A보다 1.04 ms 빨랐다. 한 프로세스의 결과로는 OLMoE 지연 변화의 방향을 정하기 어렵다.

| 조건 | 두 스텝의 top-k·정렬·softmax 시간 · 원래 / 순서 대조 / 선택을 묶음 | 두 스텝의 전문가 병합 · 원래 → 선택을 묶음 |
|---|---:|---:|
| Granite 3.0 | 3.169 / 3.205 / 0.452 ms | 80 → 74 µs |
| Granite 3.1 | 5.619 / 4.707 / 0.729 ms | 123 → 139 µs |
| OLMoE | 1.934 / 1.806 / 0.341 ms | 89 → 94 µs |

Nsight Systems가 두 디코드 스텝에서 캡처한 커널 시간 합의 중앙값이다. 확인한 모든 디코드 레이어에서 top-k, 정렬, softmax는 각 요청당 한 번에서 세션 배치당 한 번으로 줄었다. 라우터 GEMV 호출 수는 같았다. 병합은 세 모델에서 같은 커널로 실행됐다. OLMoE에서는 선택 단계가 짧아졌지만 전체 작업 완료는 지연됐다. [48회 프로파일](profile.csv.gz) · [단계별 합](stages.csv.gz) · [파형별 합](profile-wave-phases.csv) · [실제 커널 원본](kernels.csv.gz)

두 제출 순서의 A→B→A 검증에서 첫 토큰·각 스텝의 FP16 로짓, KV와 보호값이 일치했으며 타이밍 재생 480회에서 같은 토큰을 확인했다. 별도 실제 디코드 활성값 실험은 모든 층의 라우터를 두 WikiText 입력에서 비교했다. 첫·가운데·마지막 층에서 폭 1–8, 동일 점수, 8위와 9위 경계, 부호가 있는 0, softmax가 만든 순위 동률, 뒤집은 순서를 추가 검사했다. 일반 `F.linear`를 하나의 배치로 호출하면 일부 FP16 라우터 점수와 확률이 달라졌다. 예를 들어 Granite 3.1 배치 8에서 전체 점수가 일치한 요청 행은 48개 중 38개였다. 32레인 커스텀 투영과 singleton 출력을 슬라이스에 직접 쓰는 경로는 마이크로 대조에 포함했다. [타이밍과 비트 일치 행](micro-summary.csv) · [마이크로 원본](micro.csv.gz) · [동률과 레이어별 비교](ties.csv.gz) · [480회 원본](waves.csv.gz)

vLLM에는 softmax와 top-k를 융합하는 CUDA 구현이 있다. 이 실험의 비교 대상은 세 FP16 체크포인트에서 원래의 singleton GEMV 결과와 PyTorch의 전문가 슬롯 순서를 그대로 재현하는 묶음 선택이다. CUDA top-k의 동률 동작은 검증한 PyTorch 구성과 입력에서 확인했다. [vLLM 0.34.0](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/moe/topk_softmax_kernels.cu) · [PyTorch topk](https://docs.pytorch.org/docs/stable/generated/torch.topk.html)

[같은 선택에서 투영만 바꾼 대조](projection-controls/README.ko.md)는 직접 행 쓰기, 32레인 CUDA 경로와 cuBLAS 포인터 배열을 비교했다.

[두 번째 디코드 스텝과 프리필 겹침 대조](b2-overlap/README.ko.md)는 첫 Graph들을 고정하고 B2의 선택과 대기 조건을 바꿨다.

[vLLM의 융합 선택 대조](vllm-selector/README.ko.md)는 같은 점수의 실행 시간과 순서까지 포함한 정확성을 비교했다.

[주소표를 재사용하는 전체 Graph cuBLAS 대조](vendor-projection/README.ko.md)는 같은 입력 배치에서 커스텀 투영과 vendor 투영을 비교했다.

[한 워프의 정확한 융합 선택기](fused-exact/README.ko.md)는 순서가 있는 전문가 ID와 FP16 확률을 맞추며 선택 구간을 단축했다.

[융합 선택의 전체 모델 대조](fused-serving/README.ko.md)는 동시 실행에서 예약 피크와 단계별 GPU 시간, 토큰 공개 시간을 측정했다.

`e14bbce`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. [CUDA 라이브러리 빌드](../../head/prefetch/README.ko.md) 후 `bench_packed_router MODEL CORPUS OUTPUT --gemv-library LIBRARY`를 실행한다. 전체 모델은 [서빙 명령](../README.ko.md)에 `--gemv-paired router --decode-gemv-rows 2 --decode-gemv-tile 8 --share-decode-logits split --blocks 10 --offsets 122880 192512`를 지정한다. OLMoE는 `--decode-sms 32`를 사용한다. 프로파일은 `--blocks 1 --nsight`로 재실행한다. [상태](status.csv)

[PyTorch RMSNorm 묶음화 수치 대조](expert-entry-batching/README.ko.md)에서는 동일한 수식의 정규화 호출을 묶으면 일부 FP16 활성값이 달라졌다.

[요청별 FP32 합산을 보존하는 잔차·RMSNorm](expert-entry-exact/README.ko.md)은 라우터와 전문가 앞의 활성값을 정확하게 유지하며 두 번째 토큰 공개를 단축했다.

[UInt8 전문가 ID의 폭 대조](expert-id-width/README.ko.md)는 같은 선택기와 슬롯 전문가에서 논리 크기 70% 절감과 동일한 모델 피크를 기록했다.

[디코드 출력 두 버퍼의 재사용](expert-entry-banks/README.ko.md)은 같은 연산에서 주소만 바꾸고 독립 캡처로 피크를 비교했다.

[Attention과 어휘 투영의 정확한 정규화](decode-norm-banks/README.ko.md)는 정규화 결과를 투영 배열에 직접 쓰고 적용 범위를 한 단계씩 넓혔다.

[전문가 입력·출력 잔차의 독립 대조](expert-boundary/README.ko.md)는 병합 및 잔차 커널 시간을 함께 재고 두 융합의 효과를 분리했다.

[배치 RMSNorm 수치 차이의 원인 대조](norm-route-crossover/README.ko.md)는 실제 변경을 전문가 입력과 라우팅 확률로 나눠 재생했다.

[동시 서빙에서 정확한 라우터·정규화의 조합](composed-entry/README.ko.md)은 세 체크포인트에서 두 번째 토큰 완료 시점과 동시 프리필 첫 토큰 지연을 함께 측정했다.
