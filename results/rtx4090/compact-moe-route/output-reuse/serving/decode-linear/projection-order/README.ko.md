# 기존 한 요청 투영을 가중치별로 재생하는 대조

RTX 4090의 Granite 3.0 Conversation과 OLMoE ToolAgent에서, 기존 요청별 Q/K/V/O 호출을 가중치별 순서로 재배치했다. 각 cuBLAS 호출의 입력·출력 형상, 요청별 attention, RoPE, KV 기록, 전문가 및 CPU 토큰 공개는 동일했다. 새 프리필은 같은 밀집 전체 폭을 사용했다. 기존 요청과 프리필이 모든 SM을 공유하거나 32/96으로 분리된 경우를 각각 비교했다.

| 상황·SM | 기존 순서 → 가중치 순서 TTFT | 기존 순서 → 가중치 순서 기존 두 번째 토큰 |
|---|---:|---:|
| Granite Conversation · 전체 공유 | 13.27 → 14.21 ms | 42.68 → 46.92 ms |
| Granite Conversation · 96/32 | 12.37 → 12.49 ms | 45.43 → 44.40 ms |
| OLMoE ToolAgent · 전체 공유 | 68.17 → 67.19 ms | 88.44 → 84.76 ms |
| OLMoE ToolAgent · 96/32 | 60.90 → 61.01 ms | 82.76 → 82.99 ms |

두 입력과 두 GPU 제출 순서에서 얻은 독립 프로세스의 절대 시간 중앙값이다. 동일 시나리오의 native 최대 예약량은 Granite 3,452 MiB, OLMoE 15,186 MiB였다. 전체 256개 재생에서 같은 기준 해시와 토큰을 확인했고, 두 제출 순서 각각의 A→B→A 검증에서 FP16 logits·유효 KV 및 보호값이 일치했다. 단순한 호출 순서는 일관되게 빨라지지 않았다. [실행 상태](status.csv)

`e14bbce`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. `bench_private_tail_wave MODEL CORPUS OUTPUT --scenario granite_conversation|toolagent --policy control --dense-expert --attention-order request|weight --native-cap-mib 3508|15186 --blocks 8 --offsets 214016 249856`로 실행하고, 분리한 경우 `--decode-sms 32`를 추가한다.
