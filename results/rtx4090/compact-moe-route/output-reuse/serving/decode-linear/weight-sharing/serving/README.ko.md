# RTX 4090 전체 모델에서 기존 디코드의 투영 공유

실제 FP16 Granite 3.0, Granite 3.1, OLMoE에서 새 요청의 프리필과 기존 요청의 두 디코드 스텝을 겹쳐 실행했다. Mooncake Conversation과 ToolAgent에서 고른 요청 길이와 WikiText의 서로 겹치지 않는 두 입력을 썼다. 프리필은 어느 경로에서나 같은 전체 폭 전문가 커널을 사용했다. 캐시, 요청별 attention, 전문가와 어휘 출력층은 공통이다.

| 모델과 프리필/디코드 SM | 기존 호출 | 가중치 순 호출 | CTA당 한 요청 | CTA당 두 요청 | Native 예약 피크 |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 Conversation · 공유 | 42.72 ms | 45.73 ms | 38.64 ms | 46.16 ms | 3,452 MiB |
| Granite 3.0 Conversation · 96/32 | 45.63 ms | 44.35 ms | 45.40 ms | 45.09 ms | 3,452 MiB |
| Granite 3.1 ToolAgent · 공유 | 90.07 ms | 83.95 ms | 77.61 ms | 76.86 ms | 7,574 MiB |
| Granite 3.1 ToolAgent · 96/32 | 84.49 ms | 81.35 ms | 76.46 ms | 75.72 ms | 7,574 MiB |
| OLMoE ToolAgent · 공유 | 84.69 ms | 85.64 ms | 80.34 ms | 79.32 ms | 15,186 MiB |
| OLMoE ToolAgent · 96/32 | 81.88 ms | 81.37 ms | 79.42 ms | 74.55 ms | 15,186 MiB |

표는 제출부터 기존 요청의 두 번째 토큰을 CPU에 공개할 때까지의 중앙값이다. 각 칸의 32회는 두 입력, 두 제출 순서, 순서당 8회로 구성된다. 기존 경로는 요청마다 원래 Q/K/V/O를 부른다. 가중치 순서는 원래 호출을 Q, K, V, O별로 모은다. 두 커스텀 경로는 레이어마다 Q/K/V 공통 입력과 O 입력을 한 번씩 모으고 같은 CTA 출력 타일 8을 사용한다. CTA당 한 요청에서는 각 요청이 가중치 계수를 따로 읽는다.

24개 실행, 총 768회 모두 A→B→A 검사에서 FP16 logits, 유효 KV, 토큰 및 보호값이 일치했다. 각 시나리오의 같은 입력은 같은 기준 해시를 보였다. 경로를 독립 프로세스에서 실행했으므로 CTA당 한 요청과 두 요청 사이의 지연 차이는 프로세스 간 변동을 포함한다. Granite 3.0 전체 SM에서는 두 요청 경로가 기존 호출보다 느렸다. OLMoE 96/32에서 새 요청의 TTFT는 60.75→59.84 ms, 첫 기존 토큰은 43.74→41.61 ms였다. Granite 3.1 96/32에서는 기존 두 번째 토큰이 84.49→75.72 ms였으나 TTFT는 43.40→46.45 ms로 늘었다. 원본에는 각 제출의 CUDA 단계, CPU 공개 시각, 예약량, 실제 할당 피크를 함께 남겼다. [Granite 3.0](granite_conversation.csv.gz) · [Granite 3.1](granite31_toolagent.csv.gz) · [OLMoE](toolagent.csv.gz) · [실행 상태](status.csv)

`e14bbce`에서 `git apply --unidiff-zero experiment.patch`를 적용하고 [커널을 빌드한다](../README.ko.md). `bench_private_tail_wave MODEL CORPUS OUTPUT --scenario SCENARIO --policy control --dense-expert --native-cap-mib CAP --blocks 8 --offsets 131072 176128`에 SM 분할은 `--decode-sms 32`를 추가한다. `SCENARIO/CAP` 쌍은 `granite_conversation/3508`, `granite31_toolagent/7706`, `toolagent/15186`이다. 가중치 순서는 `--attention-order weight`를 추가하고, 커스텀 경로는 가중치 순서에 더해 `--decode-gemv-library LIBRARY --decode-gemv-tile 8 --decode-gemv-rows 1` 또는 `2`를 사용한다.

[후속 실험](paired/README.ko.md)은 같은 프로세스에서 호출 순서를 섞고 같은 Graph의 A/A 변동도 측정했다.

[Nsight Systems 단계별 측정](nsight/README.ko.md)은 Q/K/V/O, 어휘 투영, 전문가 투영과 병합의 시간을 각각 기록했다.
