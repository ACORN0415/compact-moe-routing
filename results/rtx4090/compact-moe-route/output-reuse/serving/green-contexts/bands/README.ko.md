# 두 번째 디코드의 후반 레이어만 전체 SM으로 인계

첫 디코드까지는 프리필 96 SM·디코드 32 SM을 사용했다. 두 번째 디코드를 OLMoE는 8+8개, Granite 3.0은 12+12개 레이어 Graph로 분리했다. 같은 숨은 상태와 KV 주소로 레이어 분할을 넘겼고, 후반만 전체 SM에서 실행하는 경로에는 앞부분 완료와 프리필 완료를 모두 GPU 이벤트로 연결했다. 전체 두 번째 디코드를 고정 파티션 또는 전체 SM으로 실행하는 두 분할 대조와 비교했다.

| 시나리오·정책 | 캡처 예약 피크 | 새 TTFT | 기존 두 번째 토큰 | 기존 토큰 최대 간격 |
|---|---:|---:|---:|---:|
| OLMoE ToolAgent · 전체 파티션 | 15,186 MiB | 62.72 ms | 82.94 ms | 35.62 ms |
| OLMoE ToolAgent · 두 묶음 전체 SM | 15,208 MiB | 66.62 ms | 81.79 ms | 35.35 ms |
| OLMoE ToolAgent · 후반부터 전체 SM | 15,206 MiB | 61.75 ms | 81.13 ms | 35.40 ms |
| OLMoE ToolAgent · 프리필을 기다린 뒤 둘째 전체 스텝 | 15,208 MiB | 58.69 ms | 87.80 ms | 40.82 ms |
| Granite Conversation · 전체 파티션 | 3,452 MiB | 12.45 ms | 45.42 ms | 20.78 ms |
| Granite Conversation · 두 묶음 전체 SM | 3,474 MiB | 12.40 ms | 43.68 ms | 18.64 ms |
| Granite Conversation · 후반부터 전체 SM | 3,472 MiB | 12.42 ms | 44.21 ms | 19.62 ms |

GPU 이벤트로 인계한 경로의 두 묶음 사이 간격은 OLMoE 약 0.005 ms, Granite 약 0.004 ms였다. OLMoE에서는 앞부분을 진행하는 동안 신규 프리필도 끝나는 조건이 실측됐다. 하지만 다른 스트림을 추가한 세 정책은 15,186·15,194·15,202 MiB 상한에 실패했고 15,218 MiB에서 통과했다. 그 시도에서 BLAS 작업 공간을 0으로 둔 전체 스텝 방식은 eager FP16 해시와 달라 시간 비교에서 제외했다. 비분할 및 분할 대조의 256개 측정이 공개 토큰을 검증했고, 각 경로에서 프리필과 디코드의 두 제출 순서를 바꾸며 FP16 logits·유효 KV 및 보호값을 검증했다. [원본 상태](status.csv)

조건별 값은 독립 프로세스의 절대 시간 중앙값이다. 더 큰 native 예약량에서도 추가한 GPU 이벤트에 드는 시간은 작았으나, 이 방식은 엄격한 15,186 MiB 상한을 유지하는 해법으로 사용할 수 없었다. 같은 스텝을 기다리는 기존 결과 및 선행연구 범위는 [전체 SM 인계](../handoff/README.ko.md)에 정리했다.

패치는 `e14bbce`에 `git apply --unidiff-zero experiment.patch`로 적용한다. `bench_private_tail_wave MODEL CORPUS OUTPUT --scenario toolagent|granite_conversation --policy control --dense-expert --decode-sms 32 --blocks 8 --offsets 215040 252928`에 OLMoE `--b2-split-at 8`, Granite `--b2-split-at 12`, `--band-policy partition|full|join`과 표에 해당하는 상한을 준다.
