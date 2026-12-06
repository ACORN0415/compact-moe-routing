# 같은 어휘 투영에서 가중치 로드와 FMA의 순서를 바꾼 대조

세 실제 FP16 모델의 어휘 가중치와 디코드 활성값을 RTX 4090에서 사용했다. 네 개씩 같은 순서로 FMA를 실행하도록 하되 같은 warp 동기화 앞에 먼저 읽는 독립 계수를 한 개 또는 네 개로 바꿨다. 둘 다 각 K 위치에서 한 번씩 같은 `ld.global.ca.b16`을 실행한다. OLMoE의 16레인·4요청·4출력 CTA에서 두 컴파일 결과는 모두 40레지스터와 스필 0이었다. SASS에서는 4개 선행 로드의 `LDG.E.U16.STRONG.SM` 네 개가 첫 FFMA 앞에 나타났다. 동기화 없이 PTX에 네 로드를 먼저 쓴 경로는 컴파일 후 로드와 FMA가 섞였다.

| 모델 · 동시 요청/CTA당 요청 | 기존 커스텀 | 계수 1개 선행 + 동기화 | 계수 4개 선행 + 동기화 |
|---|---:|---:|---:|
| Granite 3.0 · 8/4 | 341.18 µs | 648.19 µs | 360.45 µs |
| Granite 3.1 · 8/4 | 582.14 µs | 1,124.06 µs | 612.13 µs |
| OLMoE · 8/4 | 771.15 µs | 1,207.22 µs | 501.76 µs |
| OLMoE · 6/8 | 576.86 µs | 591.15 µs | 247.81 µs |
| OLMoE · 8/8 | 578.05 µs | 593.92 µs | 266.50 µs |

표는 독립 WikiText 오프셋 174080의 어휘 출력층 GPU 중앙값이다. CTA당 네 요청에서 두 Granite는 같은 동기화 대조의 절반 가까이 줄었으나 기존 커스텀보다 길었다. OLMoE에서는 같은 동기화 대조와 기존 커스텀보다 빨랐다. 6요청을 8행 CTA로 실행할 때 마지막 두 행은 마스킹한다. 시간 반복을 제외한 FP16 원소 95,707,416개를 요청별 cuBLAS와 비트 비교했고 버퍼 양 끝의 보호 행도 확인했다. 세 모델에 총 10,752개 시간 측정이 있다. 이 실험에서 HBM 읽기량은 수집하지 않았다. [입력별 중앙값](medians.csv) · [Granite 3.0](granite.csv.gz) · [Granite 3.1](granite31.csv.gz) · [OLMoE](olmoe.csv.gz) · [실행 상태](status.csv)

`c76dd24`에서 `git apply --unidiff-zero experiment.patch`를 적용하고 [어휘 출력층 빌드](../../README.ko.md) 후 `python -m experiments.compact_moe_route.bench_exact_weight_load MODEL CORPUS LIBRARY OUTPUT.csv`를 실행한다. 명령 순서는 같은 소스의 `nvcc -lineinfo -cubin` 결과를 `nvdisasm -gi`로 확인했다.

[후속 전체 모델 대조](serving/README.ko.md)는 같은 native 상한에서 기존 어휘 출력층과 커스텀 경로를 교차했다.
