# FP16 합산 순서를 보존하는 어휘 가중치 물리 배치

한 레인이 같은 순서로 소비할 FP16 계수 네 개를 가중치에서 연속 배치했다. 원래 cuBLAS의 레인 내부 FMA 순서와 레인 간 셔플은 그대로다. 같은 배치의 네 개 16비트 로드와 한 개 64비트 로드를 비교했다. OLMoE의 16레인·4출력 CTA SASS에서 두 경로는 각각 네 `LDG.E.U16.STRONG.SM` 또는 한 `LDG.E.64.STRONG.SM`을 사용했다. vLLM의 MXFP8 GEMV도 레인별 가중치를 연속 배치한다. 해당 구현은 Tensor Core에 맞춰 FP32 합산 순서를 바꾼다. [vLLM MXFP8 GEMV 소스](https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/gemv.py#L1691-L1732)

| 모델 · 동시 요청/CTA당 요청 | 기존 물리 배치 | 재배치 · 계수별 로드 | 재배치 · 한 64비트 로드 |
|---|---:|---:|---:|
| Granite 3.0 · 8/4 | 341.97 µs | 332.72 µs | 335.58 µs |
| Granite 3.0 · 8/8 | 327.79 µs | 171.84 µs | 172.03 µs |
| Granite 3.1 · 8/4 | 587.78 µs | 576.51 µs | 578.51 µs |
| Granite 3.1 · 8/8 | 564.61 µs | 300.86 µs | 302.08 µs |
| OLMoE · 8/4 | 769.74 µs | 461.31 µs | 468.64 µs |
| OLMoE · 6/8 | 569.73 µs | 233.47 µs | 228.35 µs |
| OLMoE · 8/8 | 575.44 µs | 236.72 µs | 231.01 µs |

표는 검증 WikiText 오프셋 174080의 어휘 출력층 GPU 중앙값이다. OLMoE에서는 같은 물리 배치를 사용한 두 로드 방식 모두 큰 폭으로 짧아졌다. 8요청을 하나의 CTA에 배치했을 때 벡터 로드의 계수별 로드 대비 차이는 5.71 µs였다. 입력과 가중치를 사전 배치했으며, 이 실험은 비교를 위해 원래 가중치와 재배치 사본을 모두 유지했다. 시간은 두 종류 가중치의 사전 준비를 제외한다.

세 체크포인트와 두 입력에서 총 10,752개의 재생을 기록했다. 시간 반복을 제외한 FP16 원소 95,707,416개가 단일 요청 cuBLAS와 비트 일치했고, 출력 보호 행도 유지됐다. [입력별 중앙값](medians.csv) · [Granite 3.0](granite.csv.gz) · [Granite 3.1](granite31.csv.gz) · [OLMoE](olmoe.csv.gz) · [실행 상태](status.csv)

`c76dd24`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. [어휘 출력층 빌드](../../README.ko.md) 후 `python -m experiments.compact_moe_route.bench_exact_weight_load MODEL CORPUS LIBRARY OUTPUT.csv`를 실행한다.

[전체 모델 대조](serving/README.ko.md)에서는 OLMoE 어휘 가중치의 원래 저장소 안에서 재배치했다.
