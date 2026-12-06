# 같은 CUDA Graph에서 실제 디코드 커널과 그리드 교체

RTX 4090에서 PyTorch가 캡처한 원본 Graph를 유지하고, 한 실행 Graph의 커스텀 GEMV 노드를 드라이버 API로 바꿨다. 입력, 가중치, 출력 주소와 나머지 노드는 그대로 두고 CTA당 한 요청과 네 요청의 원래 커널 및 그리드로 교대했다. 원본 Graph의 인자를 복사해 실행 Graph만 수정한다. 각 재생 전 출력에 NaN을 써서 이전 정책의 올바른 출력이 남아 있는 경우도 검출하도록 했다. [CUDA 드라이버 Graph 갱신 API](https://docs.nvidia.com/cuda/archive/12.6.2/cuda-driver-api/group__CUDA__GRAPH.html)

| RTX 4090 · 요청 8개 | 한 요청 고정 / 교체 | 네 요청 고정 / 교체 | 네 요청으로 교체하는 CPU 시간 |
|---|---:|---:|---:|
| 1,024 × 1,024 | 9.22 / 9.86 µs | 9.15 / 9.22 µs | 2.60 µs |
| 49,155 × 1,024 | 1,324.51 / 1,325.90 µs | 354.13 / 354.30 µs | 3.07 µs |
| 50,304 × 2,048 | 1,729.71 / 1,730.56 µs | 780.29 / 780.90 µs | 2.96 µs |

합성 FP16 입력·가중치에서 두 입력과 6·8요청으로 총 1,536회 재생했다. 매 재생을 요청별 cuBLAS와 비교해 FP16 원소 비교 360,131,072개가 모두 일치했다. 표는 함수와 그리드를 바꾸는 호스트 시간을 GPU 재생 시간과 따로 기록한 중앙값이다. 이 실행은 Graph 노드 하나를 교체한다. 전체 모델에서 여러 노드를 바꾸는 비용과 native 예약 피크는 별도 측정 대상이다. [두 배치 크기의 원본](micro.csv)

`8185b047`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. [기존 빌드](../README.ko.md)에 `-L/usr/local/cuda-12.6/lib64/stubs -lcuda`를 추가하고 `python -m experiments.compact_moe_route.bench_update_exact_decode_graph LIBRARY OUTPUT.csv`를 실행한다.

[전체 모델 대조](serving/README.ko.md)는 RTX 4090에서 세 모델의 같은 Graph를 사용해 커널만 교체했다. 전체 Graph를 매번 검색하는 CPU 비용도 측정했다.

[노드 캐시와 실행 Graph 복제 대조](cached-serving/README.ko.md)는 검색을 캡처 직후 한 번으로 줄이고, 미리 수정한 실행 객체의 설치 시간과 재생 구간 장치 피크를 함께 측정했다.

별도 Nsight Systems 재실행의 1,536개 NVTX 범위를 실제 CUDA Graph 커널 및 정확성 행과 연결했다. 모든 재생에서 선택한 1·4행 커널 심볼, 그리드 X·Y와 블록 폭이 일치했다. 예를 들어 6요청은 행당 한 요청 선택 시 `gridY=6`, 네 요청 선택 시 `gridY=2`였다. [실제 커널 심볼과 그리드](trace-kernels.csv.gz)
