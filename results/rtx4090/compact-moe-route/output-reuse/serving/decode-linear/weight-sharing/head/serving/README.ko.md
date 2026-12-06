# 어휘 출력층 공유의 전체 모델 동시 서빙 대조

RTX 4090에서 실제 FP16 모델 세 개의 새 프리필과 기존 요청 디코드 두 스텝을 함께 실행했다. 디코드 Q/K/V/O는 어느 경로에서나 CTA당 두 요청, 출력 타일 8로 고정했다. 바꾼 것은 기존 요청의 어휘 출력층이다. 같은 최종 정규화, FP16 연산 및 저장, Granite의 logits 스케일, 요청별 argmax와 CPU 공개 경계를 사용했다. 비교 경로는 기존 단일 요청 cuBLAS의 반복, CTA당 한 요청을 세는 커스텀 출력층, CTA당 네 요청이 계수를 공유하는 커스텀 출력층이다.

| 모델·업무·SM | 기존→네 요청의 두 번째 토큰 단축 | 한 요청→네 요청 | 동일 기존 Graph A/A | 교차 실행 예약 피크 |
|---|---:|---:|---:|---:|
| Granite 3.0 Conversation · 공유 | +1.14 ms (30/32) | +2.06 ms (32/32) | −0.08 ms | 3,456 MiB |
| Granite 3.1 ToolAgent · 공유 | +4.71 ms (21/32) | +4.32 ms (21/32) | +1.87 ms | 7,578 MiB |
| OLMoE ToolAgent · 96/32 | +4.98 ms (21/32) | +1.95 ms (20/32) | +1.53 ms | 15,188 MiB |
| OLMoE Conversation · 공유 | +2.04 ms (26/32) | +2.62 ms (25/32) | +0.12 ms | 15,340 MiB |

같은 프로세스에서 세 경로와 동일 기존 Graph를 두 번째 호출하는 A/A 대조를 교차했다. 양수는 기존 요청의 두 번째 토큰을 CPU에 빨리 공개한 시간이다. 각 입력·제출 순서·반복에서 차이를 구한 뒤 중앙값을 냈다. 특히 OLMoE Conversation에서는 두 입력을 합쳐 기존 cuBLAS와 커스텀 한 요청 경로를 둘 다 앞질렀다. [첫 토큰·최대 토큰 간격까지 포함한 쌍별 집계](paired-summary.csv)

| 모델·업무·SM | 기존 / 한 요청 / 네 요청의 두 번째 토큰 | 기존 / 네 요청의 단일 경로 예약 피크 | 캡처에 추가로 할당된 피크 |
|---|---:|---:|---:|
| Granite 3.0 Conversation · 공유 | 38.57 / 39.59 / 37.26 ms | 3,452 / 3,454 MiB | 21.12 MiB |
| Granite 3.1 ToolAgent · 공유 | 76.89 / 78.84 / 75.22 ms | 7,574 / 7,576 MiB | 51.71 MiB |
| OLMoE ToolAgent · 96/32 | 76.95 / 77.35 / 74.83 ms | 15,186 / 15,186 MiB | 65.89 MiB |
| OLMoE Conversation · 공유 | 91.55 / 95.48 / 93.74 ms | 15,336 / 15,336 MiB | 63.14 MiB |

두 번째 표는 경로당 독립 프로세스의 절대 시간 중앙값이다. 캡처 추가 할당 피크는 캡처 직전의 native 활성 할당량을 뺀 값이며 조건별 세 경로에서 같았다. Granite 두 모델의 예약 피크는 커스텀 경로에서 2 MiB 높았다. OLMoE Conversation은 독립 프로세스에서 기존 호출이 더 빨랐고, 교차 실행에서는 네 요청 경로가 더 빨랐다. 교차 대조의 실행 간 변동은 A/A 열에 나타난다. OLMoE의 비교용 Graph 세 개를 동시에 보관하면 단일 경로의 원래 상한에서 캡처가 메모리 부족으로 실패했다. [독립 프로세스 중앙값](process-medians.csv) · [실패 단계](failures.csv) · [실행 상태](status.csv)

총 896회에 앞서 각 경로에서 두 제출 순서의 A→B→A 실행으로 새 요청과 두 기존 토큰의 전체 FP16 logits, 토큰, 유효 KV와 보호값을 비교했다. 같은 모델·입력의 경로들에서 기준 해시가 모두 같았다. [Granite 3.0](granite_conversation.csv.gz) · [Granite 3.1](granite31_toolagent.csv.gz) · [OLMoE ToolAgent](toolagent.csv.gz) · [OLMoE Conversation](conversation.csv.gz)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용하고 [커널을 빌드한다](../../README.ko.md). `bench_private_tail_wave MODEL CORPUS OUTPUT --scenario SCENARIO --policy control --dense-expert --native-cap-mib CAP --attention-order weight --decode-gemv-library LIBRARY --decode-gemv-rows 2 --decode-gemv-tile 8 --blocks 8 --offsets 122880 192512`로 실행한다. 커스텀 출력층에는 `--decode-head-rows 1|4`, 교차 대조에는 `--gemv-paired head`, OLMoE ToolAgent의 SM 분할에는 `--decode-sms 32`를 추가한다. 각 상한은 실행 상태 표에 있다.

[단계별 출력 저장소를 공유한 후속 대조](../../serving/shared-output-graphs/README.ko.md)는 OLMoE 두 조건에서 원래 상한으로 교차 비교했다.

[Nsight Systems](nsight/README.ko.md)에서 OLMoE와 Granite 3.1의 어휘 출력층, 전문가 투영과 병합의 커널 시간을 각각 확인했다.
