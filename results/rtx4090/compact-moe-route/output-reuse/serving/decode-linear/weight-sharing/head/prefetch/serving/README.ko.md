# 계수 선행 로드를 적용한 전체 모델 동시 서빙

RTX 4090에서 기존 요청의 두 디코드 스텝과 새 요청 프리필을 함께 실행했다. Q/K/V/O 투영은 CTA당 두 요청으로 고정했다. 기존 cuBLAS 어휘 출력층, 기존 4행 커스텀, 계수를 바로 소비하는 8행 커스텀, 네 계수를 먼저 읽고 warp 동기화하는 8행 커스텀을 같은 프로세스에서 교차했다. 기존 4행 Graph를 다시 실행하는 A/A 대조를 포함했고, 선택 경로들이 단계별 어휘 출력 저장소를 공유했다.

| 모델·업무·SM | 기존 cuBLAS→8행 선행 로드 | 기존 4행→8행 선행 로드 | 8행 즉시 소비→8행 선행 로드 | 기존 4행 A/A | 재생 예약 피크 |
|---|---:|---:|---:|---:|---:|
| OLMoE ToolAgent · 96/32 | +3.27 ms (20/32) | +0.13 ms (17/32) | +0.07 ms (16/32) | −3.74 ms | 15,186 MiB |
| OLMoE Conversation · 공유 | +2.35 ms (23/32) | +1.04 ms (19/32) | +0.39 ms (18/32) | +0.02 ms | 15,336 MiB |
| Granite 3.1 ToolAgent · 공유 | +3.92 ms (20/32) | −1.41 ms (14/32) | −0.09 ms (15/32) | −2.70 ms | 7,574 MiB |

양수는 같은 입력·제출 순서·반복에서 기존 요청의 두 번째 토큰을 CPU에 앞당긴 시간의 중앙값이다. OLMoE Conversation에서는 기존 4행 대조보다도 빨랐다. ToolAgent의 커스텀 경로끼리 시간 차이는 A/A보다 작았고, Granite 3.1에서 기존 4행의 중앙값이 더 짧았다. [교차 지연과 토큰 간격](paired-summary.csv)

8행 선행 로드를 별도 프로세스에서 실행한 두 번째 토큰 중앙값은 OLMoE ToolAgent 76.39 ms, Conversation 90.64 ms, Granite 3.1 72.17 ms였다. OLMoE 두 조건 모두 기존 예약 피크를 유지했다. 두 제출 순서와 A→B→A 입력에서 전체 FP16 logits, 토큰, 유효 KV와 보호값을 비교했고, 타이밍 재생 576회에서 같은 기준 토큰을 확인했다. [독립 프로세스 원본 집계](independent-summary.csv) · [실행 상태](status.csv)

- [OLMoE ToolAgent 교차](toolagent-paired-15186.csv.gz) · [독립](toolagent-prefetch8-15186.csv.gz)
- [OLMoE Conversation 교차](conversation-paired-15336.csv.gz) · [독립](conversation-prefetch8-15336.csv.gz)
- [Granite 3.1 교차](granite31_toolagent-paired-7706.csv.gz) · [독립](granite31_toolagent-prefetch8-7706.csv.gz)

[Nsight Systems 대조](nsight/README.ko.md)에는 두 8행 로드 정책의 실제 어휘층 커널과 같은 전문가 병합의 GPU 시간이 있다.

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용하고 [기본 어휘 출력층 전체 모델 대조](../../serving/README.ko.md)와 같은 공통 인자를 사용한다. 교차 비교는 `--gemv-paired prefetch --share-decode-logits split`, 독립 실행은 `--decode-head-rows 8 --decode-head-load prefetch4_sync`을 사용한다.
