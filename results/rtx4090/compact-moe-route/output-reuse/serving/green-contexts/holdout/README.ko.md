# 같은 native 피크에서의 SM 분할을 독립 입력으로 검증

RTX 4090에서 [초기 Granite 탐색](../pilot/README.ko.md)의 프리필 96 SM·디코드 32 SM을 Granite 3.0 1B A400M, Granite 3.1 3B A800M 및 OLMoE-1B-7B의 독립 입력에 적용했다. 두 CUDA 스트림이 전체 SM을 사용하는 경로, 64/64, 32/96도 각각 별도 프로세스로 실행했다. 모두 밀집 전체 폭 MoE와 같은 사유 16토큰 KV 용량을 사용했다. 새 입력 오프셋 221184·250880에서 두 GPU 제출 순서를 교차했고, 입력을 같은 주소에 A→B→A로 넣어 각 순서에서 eager 기준과 FP16 logits·유효 KV·토큰·보호값을 비트 단위로 확인했다. [실행 상태](status.csv)

| 모델·시나리오 | 전체 공유 → 96/32 TTFT | 전체 공유 → 96/32 기존 2번째 토큰 | 전체 공유 → 96/32 기존 최대 토큰 간격 |
|---|---:|---:|---:|
| OLMoE Conversation | 62.18 → 51.06 ms | 100.77 → 97.80 ms | 34.75 → 39.18 ms |
| OLMoE ToolAgent | 65.22 → 59.26 ms | 83.68 → 80.70 ms | 36.46 → 34.75 ms |
| Granite 3.0 Conversation | 14.86 → 12.40 ms | 46.71 → 45.46 ms | 18.82 → 20.84 ms |
| Granite 3.0 ToolAgent | 15.75 → 12.74 ms | 49.32 → 45.60 ms | 22.07 → 20.83 ms |
| Granite 3.1 Conversation | 38.20 → 36.16 ms | 83.00 → 82.34 ms | 31.30 → 35.99 ms |
| Granite 3.1 ToolAgent | 44.96 → 43.20 ms | 88.42 → 82.50 ms | 33.07 → 35.77 ms |

표는 두 입력과 두 제출 순서를 합친 경로별 독립 실행의 중앙값이다. 기존 요청의 최대 간격은 첫 공개 토큰부터 두 번째 공개 토큰까지를 각 요청에서 잰 뒤 그 실행의 최댓값을 사용했다. 특히 OLMoE ToolAgent에서는 각 입력에서 TTFT 5.17·5.67 ms, 기존 두 번째 토큰 2.19·3.80 ms, 기존 최대 간격 0.86·2.37 ms가 각각 줄었다. 64/64와 32/96은 기존 토큰을 더 먼저 반환하는 경우가 있었고 신규 TTFT는 주로 길어졌다. [768개 GPU·CPU 원본](replays.csv.gz)

시나리오마다 네 방식의 native 최대 예약량은 동일했다. OLMoE는 Conversation 15,336 MiB, ToolAgent 15,186 MiB에 상한을 걸어 실행했다. Granite 3.0의 두 조건은 3,452·3,436 MiB, Granite 3.1은 7,396·7,574 MiB에 도달했다. NVML 프로세스 트리의 샘플 피크는 OLMoE ToolAgent의 전체 공유와 96/32에서 각각 16,276 MiB로 같았다. 네 방식을 모두 비교할 때 시나리오 안의 NVML 샘플 피크 차이는 최대 6 MiB였다. NVML에는 모델 초기화도 포함된다. [메모리 피크](memory.csv) · [NVML 원본 시계열](nvml-samples.csv.gz)

초기 탐색과 같은 패치를 사용하고 `bench_private_tail_wave MODEL CORPUS OUTPUT --scenario CASE --policy control --dense-expert --blocks 8 --offsets 221184 250880`에 [상태 파일](status.csv)의 상한과 SM 배정을 준다. `monitor_gpu_process_tree`를 사용해 프로세스 트리의 상주 바이트를 표본 추출했다. 이 결과는 정적 Green Context 대조로, 요청마다 자원 수를 바꾸는 서빙 스케줄러의 지연을 측정하지 않는다.

후속 대조는 첫 디코드를 파티션에서 마친 뒤 두 번째 스텝의 SM 자격을 바꾸고, 프리필만 제한하는 방식도 평가했다. [이벤트 기반 전체 SM 사용](../handoff/README.ko.md)
