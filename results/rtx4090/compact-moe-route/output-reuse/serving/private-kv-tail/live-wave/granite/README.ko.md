# Granite 3.0과 3.1의 캐시 추가·디코드 동시 실행

RTX 4090의 Granite 3.0 1B A400M Instruct와 Granite 3.1 3B A800M Instruct에서 FP16으로 검증했다. 공개 Mooncake Conversation 및 ToolAgent의 [도착 모델](../../README.ko.md)에서 기존 요청 여덟 개와 캐시 추가 길이를 골랐고, 실제 WikiText-2 토큰으로 각 모델의 KV를 채웠다. 가중치, KV, 출력과 잔차 곱셈의 FP16 경계를 유지했다. 비임대는 FC2 128열, 임대는 256열이었다. 조기 임대와 전체 스텝 종료 후 임대는 같은 작업 주소와 Graph를 사용했다.

| 모델·시나리오 | 접두부+추가 토큰 | 첫 디코드에서 풀어 준 층 | 사용한 KV 꼬리 | 공통 예약 피크 |
|---|---:|---:|---:|---:|
| Granite 3.0 Conversation | 512+386 | 4 | 244 KiB | 3,508 MiB |
| Granite 3.0 ToolAgent | 512+422 | 7 | 540 KiB | 3,496 MiB |
| Granite 3.1 Conversation | 512+797 | 8 | 453 KiB | 7,492 MiB |
| Granite 3.1 ToolAgent | 2,560+816 | 6 | 592 KiB | 7,706 MiB |

오프셋 184320·252928에서 10개 블록을 실행했다. 각 블록은 두 GPU 제출 순서에서 비임대, 독립적으로 다시 캡처한 비임대, 전체 스텝 종료 후 임대, 조기 임대를 무작위로 재생했다. 같은 블록과 제출 순서에서 대응시킨 차이의 중앙값을 표에 적었다. 양수는 조기 임대가 먼저 끝났음을 뜻한다.

| 모델·시나리오 | 조기 임대 TTFT 개선, 전체 스텝 임대 대비 | 조기 임대 TTFT 개선, 비임대 대비 | 기존 요청 두 번째 토큰 개선, 비임대 대비 |
|---|---:|---:|---:|
| Granite 3.0 Conversation | +10.66 / +11.01 ms | +0.07 / +0.17 ms | −0.03 / −0.03 ms |
| Granite 3.0 ToolAgent | +10.95 / +10.78 ms | +0.12 / +0.06 ms | −0.04 / +0.03 ms |
| Granite 3.1 Conversation | +9.32 / +10.02 ms | −0.47 / +0.93 ms | −0.41 / +0.55 ms |
| Granite 3.1 ToolAgent | +9.72 / +9.91 ms | +0.38 / +0.27 ms | −3.06 / +3.79 ms |

Granite 3.0에서는 전체 스텝 임대의 기존 디코드 스텝 간 GPU 간격이 0.22–0.23 ms, Granite 3.1에서는 0.59–0.61 ms였다. 조기 임대에서는 두 모델 모두 약 0.01 ms였다. 간격에는 첫 토큰의 GPU 패킹과 호스트 복사도 들어간다. Granite 3.1의 독립 비임대 대조에서도 기존 요청의 두 번째 토큰 차이가 한 입력에서 3.98 ms까지 관측됐다. 이 결과로 비임대 대비 안정적인 서빙 개선을 확인할 수 없다.

프리필 우선 제출로 A→B→A 입력을 바꿔 새 요청의 마지막 logits, 기존 두 디코드의 logits, 커밋 KV 및 보호값을 eager 기준과 비트 단위로 비교했다. 두 제출 순서를 포함한 640개 시간 측정에서도 공개 토큰이 일치했다. 네 정책은 시나리오별로 같은 프로세스에 캡처했다. 표의 예약량을 개별 정책의 최소 상한으로 해석할 수 없다.

`e14bbce`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. `python -m experiments.compact_moe_route.bench_private_tail_wave MODEL CORPUS OUTPUT --scenario granite_conversation|granite_toolagent|granite31_conversation|granite31_toolagent --duplicate-control --blocks 10 --offsets 184320 252928`로 각 모델을 실행했다.
