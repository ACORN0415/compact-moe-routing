# 같은 디코드에서 두 번째 스텝에 전체 SM을 다시 쓰는 시점

[이전 대조](../holdout/README.ko.md)의 RTX 4090 및 96/32 SM 설정에서 16토큰 KV와 2,048열 OLMoE 또는 1,024열 Granite 밀집 전문가를 유지했다. 기존 첫 디코드의 토큰 패킹과 고정 호스트 복사 이후 GPU 이벤트를 기록하여 모든 정책에 같은 시작 경계를 적용했다. 두 번째 디코드를 파티션에서 계속 실행하거나, 전체 SM에서 바로 실행하거나, 프리필 완료 이벤트까지 함께 기다리게 했다. 호스트 선택은 그 시작 이벤트를 기다린 시점에 프리필이 완료됐을 때만 전체 SM Graph를 선택했다. 같은 호스트 확인을 하고 항상 파티션을 쓰는 대조와 고정 파티션 두 번도 포함했다.

Bullet은 프리필만 SM 수를 제한하는 설정을 평가했고, DuetServe와 PD-Multiplexing은 단계별 GPU 자원 조정을 탐색했다. 여기서는 첫 토큰이 독립적으로 공개되는 실제 MoE 실행에서 같은 Graph 두 개의 선택과 이벤트 의존성만 바꿨다. [Bullet](https://arxiv.org/html/2504.19516v2) · [DuetServe](https://arxiv.org/abs/2511.04791) · [SGLang PD-Multiplexing](https://www.lmsys.org/blog/2025-09-28-pdmux/)

| 시나리오·B2 정책 | TTFT 변화 | 기존 두 번째 토큰 시간 감소 | 기존 최대 토큰 간격 감소 | 기존 GPU 복사 이후 B2 시작 대기 |
|---|---:|---:|---:|---:|
| Granite 3.0 Conversation · 전체 SM 즉시 | −0.08 ms | +1.99 ms | +2.12 ms | 0.002 ms |
| Granite 3.0 Conversation · 프리필 완료 후 전체 SM | −0.04 ms | +2.09 ms | +2.19 ms | 0.002 ms |
| Granite 3.0 Conversation · 호스트 선택 | −0.05 ms | +1.71 ms | +1.77 ms | 0.259 ms |
| OLMoE ToolAgent · 전체 SM 즉시 | −3.94 ms | +2.07 ms | +1.94 ms | 0.004 ms |
| OLMoE ToolAgent · 프리필 완료 후 전체 SM | +4.61 ms | −4.35 ms | −7.28 ms | 12.601 ms |
| OLMoE ToolAgent · 호스트 선택 | +1.67 ms | +4.62 ms | +0.69 ms | 0.368 ms |

양수는 고정 파티션과 짝지은 시간이 줄었다는 뜻이다. 호스트 선택은 Granite의 24개 비교에서 모두 전체 SM, OLMoE의 24개 비교에서 모두 고정 파티션을 선택했다. OLMoE의 같은 파티션을 다시 재생한 A/A에서도 TTFT 3.71 ms와 기존 두 번째 토큰 4.33 ms의 중앙값 차이가 관측됐다. 호스트 선택과 파티션 사이의 차이를 선택 알고리즘의 개선으로 해석하기 어렵다. Granite에서는 GPU 이벤트만 사용한 두 전체 SM 경로의 이득이 A/A의 0.10 ms보다 컸다.

프리필만 제한하고 디코드 두 스텝에 처음부터 전체 SM을 허용한 독립 대조에서, Granite 96/128은 TTFT 14.23 ms와 기존 두 번째 토큰 41.65 ms였다. 첫 디코드도 32 SM에 둔 뒤 GPU 이벤트로 넘긴 경로의 해당 중앙값은 12.47 ms와 43.28 ms였다. OLMoE의 독립 96/128은 82.96 ms와 80.05 ms였다. 두 요청을 더 빨리 끝내기를 원하는 조건과 새 첫 토큰을 앞당기려는 조건은 서로 다른 선택을 만든다.

두 B2 Graph를 함께 예약하는 캡처는 각각 Granite 3,474 MiB와 OLMoE 15,208 MiB였다. 별도 프로세스에서 한 B2 Graph만 갖는 대조보다 캡처 예약량이 22 MiB 높았고, 재생의 최대 예약량 차이는 24 MiB였다. OLMoE에서 15,186·15,188·15,194·15,202 MiB는 두 번째 스트림의 Q 투영 준비에서 20 MiB 할당에 실패했고, 15,218 MiB는 통과했다. Granite는 3,508 MiB 상한 아래에서 통과했다. 480개 시간 측정 및 별도의 두 순서 A→B→A 검증에서 같은 입력의 출력·KV 기준이 일치했다. [상한 시도](status.csv)

`e14bbce`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. `bench_private_tail_wave MODEL CORPUS OUTPUT --scenario granite_conversation|toolagent --policy control --dense-expert --decode-sms 32 --handoff compare --blocks 6 --offsets 219136 255488` 및 표의 native 상한으로 실행한다. 프리필만 제한하는 대조는 `--handoff` 대신 `--asymmetric-decode`를 주고 SM 수를 32·64·96으로 지정한다.

Nsight에서 프리필 및 첫 디코드는 각기 다른 Green Context, 전체 SM으로 넘긴 두 번째 디코드는 기본 context에서 실행됨을 확인했다. [Graph 단계와 GPU 커널](nsight/README.ko.md)
