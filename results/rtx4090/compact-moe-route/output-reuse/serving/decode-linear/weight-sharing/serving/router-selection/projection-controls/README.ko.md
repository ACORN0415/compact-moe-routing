# 같은 라우터 선택에서 FP16 점수 투영을 바꾼 대조

세 FP16 체크포인트의 라우터에서 top-k와 softmax는 모두 [같은 배치 선택](../README.ko.md)으로 고정했다. 기준은 singleton GEMV 결과를 모으는 경로다. 다른 경로는 singleton `mm.out`이 각 점수 행에 직접 기록하거나, 요청별 32레인 FP32 합산을 한 CUDA 그리드로 실행한다. 사전에 고른 32레인 경로는 한 블록에서 요청 행을 독립적으로 처리하고 한 번에 네 전문가의 점수를 계산한다. 별도 마이크로 실험에 cuBLAS 포인터 배열 GEMV도 넣었다. [cuBLAS GEMV batched](https://docs.nvidia.com/cuda/archive/12.6.3/cublas/index.html#cublas-t-gemvbatched)

| 모델 · 요청 수 | 마이크로 GPU 시간 · singleton 후 모으기 / 직접 쓰기 / 32레인 / cuBLAS 포인터 배열 |
|---|---:|
| Granite 3.0 · 8 | 23.30 / 22.45 / 12.85 / 12.53 µs |
| Granite 3.1 · 8 | 25.52 / 24.64 / 13.87 / 13.28 µs |
| OLMoE · 6 | 20.95 / 20.16 / 13.22 / 12.18 µs |

표는 투영, 선택 및 전문가 입력을 모으는 작업의 중앙값이다. cuBLAS 포인터 배열은 이 단계에서 독립 입력 행의 주소를 받아 계산한다. 실제 디코드 활성값으로 모든 레이어와 두 오프셋, 폭 1·2·4·6·8을 검사했다. 각 경로에서 3,024개의 실제 입력 행 비교와 48개의 합산 트리 상쇄 입력이 원래 라우터 점수, 순서가 있는 ID 및 FP16 확률과 일치했다. 8·16·32레인 후보의 비교에는 다른 레인의 점수 비트가 달라진 경우도 포함했다. [전체 층과 상쇄 입력](projection-checks.csv.gz) · [마이크로 원본](micro.csv.gz) · [모든 폭과 정책](micro-summary.csv)

| RTX 4090 조건 | 두 디코드 스텝의 라우터 투영 · singleton → 32레인 | 두 번째 토큰 단축 · 직접 쓰기 / 32레인 / 동일 Graph A/A | 32레인 개선 쌍 | native 예약 피크 |
|---|---:|---:|---:|---:|
| Granite 3.0 Conversation · 전체 SM | 0.769 → 0.181 ms | +0.032 / +0.611 / −0.014 ms | 28/40 | 3,454 MiB |
| Granite 3.1 ToolAgent · 전체 SM | 1.560 → 0.455 ms | −0.612 / +1.435 / +1.135 ms | 25/40 | 7,574 MiB |
| OLMoE ToolAgent · 디코드 32 SM | 0.639 → 0.309 ms | −2.373 / −1.051 / +0.390 ms | 18/40 | 15,186 MiB |

투영 시간은 Nsight Systems의 CUDA 커널 합이고, 토큰 시간은 프로파일 없이 측정한 두 제출 순서의 대응 중앙값이다. 라우터 투영은 레이어마다 요청 수만큼 호출하던 것을 한 번으로 줄였다. Granite 3.0에서 전체 두 번째 토큰이 0.611 ms 빨라졌다. Granite 3.1의 차이는 동일 Graph A/A와 가깝고, OLMoE의 두 번째 토큰은 오히려 늦었다. 전문가 병합의 구현은 같다. A→B→A에서 첫·후속 로짓, 토큰, KV와 보호값을 확인한 뒤 타이밍 재생 480회와 프로파일 재생 48회가 검증을 통과했다. NVML은 조건마다 각 경로를 포함한 프로세스 전체를 관측했다. [대응 지연](pairs.csv) · [집계](summary.csv) · [단계와 GPU 커널](profile-wave-phases.csv) · [프로파일 원본](profile.csv.gz) · [커널 원본](kernels.csv.gz) · [메모리](memory.csv)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용하고 [CUDA 라이브러리](../../../head/prefetch/README.ko.md)를 빌드한다. `bench_packed_router`에 `--gemv-library LIBRARY --verify-projection`을 사용한다. 전체 모델은 [이전 명령](../README.ko.md)에서 `--gemv-paired router-projection`으로 바꾼다. [480회 원본](waves.csv.gz) · [NVML 샘플](nvml-samples.csv.gz) · [실행 상태](status.csv)
