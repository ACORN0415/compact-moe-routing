# 요청별 FP32 합산 순서를 보존하는 디코드 잔차·RMSNorm 융합

PyTorch의 RMSNorm 호출을 요청 묶음으로 키우면 작은 FP16 활성값 차이가 생겼다. 새 경로는 요청당 CTA 하나에서 기존 singleton CUDA 평균의 네 FP32 누산기와 축소 순서를 재현한다. Granite에서 attention에 잔차 배율을 곱할 때와 원래 상태에 더할 때 각각 FP16으로 반올림한다. 제곱 평균과 역 RMS는 FP32, 정규화 출력과 가중치 곱은 원래 FP16 경계를 사용한다. 융합 잔차·정규화 자체는 FlashInfer와 vLLM에 선례가 있다. 이 실험은 지정한 PyTorch의 행별 결과를 비트 단위로 지키며 여러 요청의 독립 주소를 한 커널로 읽고, 정규화 출력을 슬롯 전문가가 바로 읽는 배열에 놓는다. [단순 묶음의 실패](../expert-entry-batching/README.ko.md) · [PyTorch 축소 코드](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/Reduce.cuh) · [FlashInfer 융합](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html)

ExactLoop도 PyTorch 2.14의 네 누산기와 축소 트리를 단일 BF16 RMSNorm으로 재현했다. 논문 §4.2에서 잔차 덧셈은 PyTorch 연산으로 실행했다. VeXact는 학습과 서빙의 정렬을 위해 RMSNorm·행렬곱·MoE에 배치 불변 커널을 적용했다. 여기서는 MoE 디코드에서 요청별 잔차의 FP16 반올림과 RMSNorm을 한 호출에 지키며, 같은 라우터·슬롯 전문가 앞에서 입출력 복사와 동시 실행의 영향을 실측했다. [ExactLoop §4.2](https://arxiv.org/html/2611.05150v1#S4.SS2) · [VeXact §3.1](https://arxiv.org/html/2605.14220v1#S3.SS1)

두 WikiText 입력의 첫·중간·마지막 층에서 실제 attention 출력과 원래 상태를 캡처했다. 요청 폭 1·2·4·6·8과 A→B→A 재생에서 모델당 378행을 확인했다. 두 융합 경로에서 잔차·정규화 활성값·singleton GEMV 점수·전문가 ID·FP16 확률이 모두 같았다. 비계측 호출로 꺼낸 FP32 역 RMS도 모델마다 모든 행에서 일치했다. 라우터를 포함한 독립 Graph의 이벤트 중앙값은 Granite 3.0에서 103.02→18.42 µs, Granite 3.1에서 107.97→20.63 µs, OLMoE에서 76.03→17.54 µs였다. Granite는 8행, OLMoE는 6행 결과다. [정확성과 타이밍 원본](micro.csv.gz) · [모든 폭](micro-summary.csv)

| RTX 4090 동시 실행 | 두 번째 토큰 CPU 단축 · 입력 복사 포함 | 두 번째 토큰 CPU 단축 · 독립 주소 | 같은 기준 Graph A/A | 첫 토큰 CPU 단축 · 별도 프리필 | Native 예약 피크 |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 · 전체 SM | 4.109 ms · 30/32 | 4.282 ms · 29/32 | 0.236 ms | −0.318 ms | 3,454 MiB |
| Granite 3.1 · 전체 SM | 6.505 ms · 26/32 | 8.238 ms · 26/32 | 1.545 ms | −1.605 ms | 7,574 MiB |
| OLMoE · 디코드 32 SM | 2.150 ms · 20/32 | 5.269 ms · 22/32 | −2.322 ms | +1.929 ms | 15,186 MiB |

GPU와 CPU 공개를 각각 기록했다. 두 토큰 처리의 CPU 단축은 각 입력·제출 순서를 맞춘 쌍의 중앙값이며 표의 분수는 빨라진 수다. 입력을 먼저 복사하는 융합과 독립 주소를 바로 읽는 융합을 직접 짝지으면 CPU 차이의 중앙값은 0.033·0.355·0.183 ms였다. 전체 네 Graph의 native 예약·할당 피크는 모델마다 같았고 재생 시 추가 할당은 512 B였다. 합산 프로세스 NVML은 4,292·8,568·16,278 MiB였다. [짝지은 값](pairs.csv) · [원본](waves.csv.gz) · [메모리](memory.csv) · [NVML 시계열](nvml-samples.csv.gz)

| 모델 | B2의 O 투영 후 첫 라우터 GEMV 전 커널 시간 합 · 기존 / 복사 / 독립 주소 | 커널 호출 수 · 기존 / 복사 / 독립 주소 | B2 전문가 병합 · 기존 / 독립 주소 |
|---|---:|---:|---:|
| Granite 3.0 | 2,242 / 118 / 69 µs | 1,920 / 72 / 24 | 27.8 / 27.8 µs |
| Granite 3.1 | 4,102 / 242 / 148 µs | 2,560 / 96 / 32 | 53.9 / 53.6 µs |
| OLMoE | 1,553 / 131 / 95 µs | 864 / 48 / 16 | 34.5 / 39.7 µs |

Nsight에서는 요청마다 실행하던 FP32 변환·제곱·평균·역제곱근·곱과 잔차 연산이 층마다 한 커널로 바뀌었다. 복사 경로는 앞에 입력 결합 두 호출을 더한다. 라우터 선택, 슬롯 전문가와 병합은 고정했다. 시간은 별도 프로파일에서 관측한 커널 구간을 합한 뒤 네 입력·순서 조합의 중앙값을 취했다. [단계별 합](profile-summary.csv) · [파형별 합](profile-wave-phases.csv) · [Granite 3.0 커널](kernels-granite_conversation.csv.gz) · [Granite 3.1 커널](kernels-granite31_toolagent.csv.gz) · [OLMoE 커널](kernels-toolagent.csv.gz)

새 입력으로 A→B→A를 재생해 원래 프리필과 두 디코드 스텝의 FP16 로짓·토큰·KV·보호값 지문을 확인했다. 타이밍 384회와 프로파일 48회에서 기준 토큰이 모두 일치했다. 모델별 한 프로세스의 두 토큰 동시 실행 결과다. [프로파일 타이밍](profile.csv.gz) · [상태](status.csv)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용한다. `nvcc -O3 -arch=sm_89 -std=c++17 --shared -Xcompiler=-fPIC experiments/compact_moe_route/exact_expert_entry.cu -o exact_expert_entry.so`로 빌드한다. [앞선 비교](../fused-serving/README.ko.md)와 같은 예산·옵션으로 `--gemv-paired router-exact-entry --expert-entry-library LIBRARY`를 사용한다. 독립 대조는 `python -m experiments.compact_moe_route.bench_decode_expert_entry MODEL CORPUS SELECTOR.so ENTRY.so OUTPUT.csv`로 실행한다. [실험 코드](experiment.patch)
