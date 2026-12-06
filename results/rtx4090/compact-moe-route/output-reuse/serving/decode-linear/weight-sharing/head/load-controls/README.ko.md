# 같은 CTA 형상에서 어휘 출력층의 가중치 로드를 바꾼 대조

RTX 4090에서 실제 세 체크포인트의 어휘 가중치와 디코드 입력을 사용했다. CTA당 요청 수, 출력 폭 4, 누산 순서, 입력 배열, Graph 호출 수를 맞췄다. 두 커스텀 경로는 같은 PTX `ld.global.ca.b16`으로 같은 FP16 계수를 읽되, 한 경로는 한 번 읽어 요청마다 재사용하고 다른 경로는 각 요청에서 다시 읽는다. 컴파일러가 로드를 합치지 않았는지 라인 정보가 있는 SASS로 확인했다. 두 경우 모두 같은 `LDG.E.U16.STRONG.SM` 명령을 사용했다. [레지스터와 계수 로드 위치](sass.csv)

| 모델 · CTA당 요청 | 기존 커스텀 | 계수 한 번 로드 | 요청마다 계수 로드 |
|---|---:|---:|---:|
| Granite 3.0 · 4 | 343.81 µs | 636.93 µs | 378.88 µs |
| Granite 3.0 · 8 | 325.86 µs | 174.08 µs | 358.91 µs |
| Granite 3.1 · 4 | 584.85 µs | 1,083.39 µs | 637.94 µs |
| Granite 3.1 · 8 | 563.92 µs | 297.50 µs | 599.04 µs |
| OLMoE · 4 | 771.07 µs | 1,133.57 µs | 820.22 µs |
| OLMoE · 8 | 573.95 µs | 394.24 µs | 791.84 µs |

표는 실제 요청 여덟 개와 검증 오프셋 174080의 GPU Graph 시간 중앙값이다. 입력을 미리 연결했다. CTA당 네 요청에서 두 명령 경로는 40레지스터를 쓰지만 단일 로드 경로가 더 느렸다. CTA당 여덟 요청에서는 두 입력 오프셋 모두 계수 한 번 로드가 요청마다 로드하는 경로보다 빨랐다. 이때 레지스터 수와 명령 배치도 다르다. SASS 집계는 정적 명령 위치 수다. HBM 읽기 바이트와 L2 적중률은 이 실행에서 측정하지 않았다. [두 입력의 중앙값](medians.csv)

시간 반복을 제외해도 세 체크포인트에서 FP16 원소 40,423,008개가 요청별 cuBLAS와 비트 일치했다. 총 4,608개 GPU 재생 시간을 저장했다. [Granite 3.0](granite.csv.gz) · [Granite 3.1](granite31.csv.gz) · [OLMoE](olmoe.csv.gz)

`8185b047`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. [기존 방식으로](../../README.ko.md) 라이브러리를 빌드하고 `python -m experiments.compact_moe_route.bench_exact_weight_load MODEL CORPUS LIBRARY OUTPUT.csv`를 실행한다. 명령 위치 수는 `nvcc -O3 -arch=sm_89 -std=c++17 -lineinfo -cubin`과 `nvdisasm -gi`의 소스 라인 주석에서 계수 로드에 대응하는 `LDG`를 셌다.
