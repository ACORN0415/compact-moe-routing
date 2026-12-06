# 기존 FP16 결과를 보존하는 디코드 투영의 계수 공유

RTX 4090의 [복원한 단일 요청 GEMV](../reduction-tree/README.ko.md)와 같은 FP32 누산 레인, FMA 순서, 셔플 거리 및 최종 FP16 변환을 사용했다. 한 CTA가 여러 요청을 함께 처리할 때 가중치 계수 하나를 레지스터에 한 번 읽고, 요청마다 분리한 FP32 누산기에 각각 반영한다. 주소 배열로 독립한 입력을 읽거나, Q/K/V 공통 입력을 레이어당 한 번 모으는 경로를 비교했다.

세 모형의 실제 입력을 사용해 단일 가중치와 세 레이어의 QKV 회전에서 총 18,720개 Graph 지연을 기록했다. 각 형태·입력·정책의 별도 GPU 정확성 검사에서 19,617,792개 출력 원소가 원래 단일 요청 cuBLAS와 비트 일치했다. 이 횟수에는 같은 출력을 쓰는 CUDA 시간 반복을 중복 집계하지 않았다.

| 모델·동시 요청 수 | 단일 요청 cuBLAS 반복 | 커스텀 커널에서 CTA당 한 요청 | 여러 요청이 계수를 공유 |
|---|---:|---:|---:|
| Granite 3.0 · 8개 | 172.35 µs | 41.98 µs | 35.52 µs |
| Granite 3.1 · 8개 | 250.80 µs | 68.61 µs | 63.49 µs |
| OLMoE · 2개 | 106.11 µs | 110.59 µs | 101.33 µs |
| OLMoE · 4개 | 209.92 µs | 155.65 µs | 116.74 µs |
| OLMoE · 8개 | 452.50 µs | 228.35 µs | 170.99 µs |

표는 세 레이어 QKV를 돌리고 GPU에 미리 배치한 주소를 사용한 조건이다. 오프셋 208896에서 CTA 크기를 선택해 오프셋 252928에서 실행한 중앙값을 썼다. 한 요청 대조도 하나의 커스텀 Graph 커널에서 여러 요청을 처리하지만, 각 CTA가 자기 요청의 가중치를 별도로 읽는다. OLMoE에서는 이 대조에 비해 4·8요청이 각각 약 25.0%와 25.1% 더 짧았다. 입력을 레이어당 한 번 모으는 비용을 포함한 OLMoE 8요청도 168.69 µs였다. [선택한 설정과 별도 입력](held-qkv.csv)

회전에서 QKV 가중치의 합은 Granite 3.0 12 MiB, Granite 3.1 22.5 MiB, OLMoE 72 MiB다. 이는 격리된 투영 지연이며 전체 디코드의 메모리 대역폭, 병합, 토큰 간격 또는 처리량과는 별도로 기록했다. [Granite 3.0](granite.csv.gz) · [Granite 3.1](granite31.csv.gz) · [OLMoE](olmoe.csv.gz)

`nvcc -O3 -arch=sm_89 -std=c++17 --shared -Xcompiler=-fPIC experiments/compact_moe_route/exact_decode_gemv.cu -o exact_decode_gemv.so`로 빌드한다. `bench_exact_decode_gemv MODEL CORPUS exact_decode_gemv.so OUTPUT --repeats 16`으로 같은 설정을 다시 실행한다.

별도 수치 검사에서 실제 Q/K/V/O의 다섯 행렬 형태에 부호 있는 0, FP16 비정규수, 큰 값과 상쇄를 포함한 여덟 입력을 넣었다. 총 640개 경로·입력 조합에서 720,896개 출력이 기준과 비트 일치했다. `--edges-only`로 재실행할 수 있다. [Granite 3.0](edges/granite.csv) · [Granite 3.1](edges/granite31.csv) · [OLMoE](edges/olmoe.csv)

- [실제 모델 전체의 동시 프리필·디코드](serving/README.ko.md)
- [세 모델의 어휘 출력층](head/README.ko.md)
- [같은 CUDA Graph의 커널 교체 대조](graph-update/README.ko.md)
- [Azure 도착 시각을 재생한 지속 서빙](serving/trace-queue/README.ko.md)

Cooper 등은 자체 FP32 합산 순서를 고정해 GPU 세대 간 GEMM을 재현했다. CoRun은 프리필을 분리하고 고정 모양 배치 디코드를 사용했고, LLM-42는 고정 모양 경로에서 후보 토큰을 검증한다. 여기서 비교한 경로는 RTX 4090의 기존 단일 요청 FP16 투영 결과에 비트를 맞춘 채 독립한 요청을 함께 실행한다. 사전에 복원한 행렬 형태별 순서와 같은 GPU·소프트웨어 스택을 썼다. [Cooper 등](https://arxiv.org/abs/2609.25624) · [CoRun](https://arxiv.org/abs/2608.14376) · [LLM-42](https://arxiv.org/abs/2601.17768)
