# 같은 프로세스에서 교차한 디코드 투영 대조

RTX 4090에서 세 실제 FP16 모델과 Mooncake Conversation·ToolAgent 길이를 사용했다. 새 프리필 Graph를 한 번 캡처한 뒤, 동일 CUDA 스트림과 메모리 풀에 네 기존 요청 디코드 경로를 캡처했다. 경로는 원래 요청 순서, 원래 가중치 순서, CTA당 한 요청을 처리하는 커스텀 커널, CTA당 두 요청을 처리하는 커스텀 커널이다. 같은 한 요청 Graph의 재호출도 A/A 대조에 넣었다. 두 독립 입력과 두 제출 순서를 쓰고, 각 입력·순서·반복 내에서 호출을 섞었다.

| 모델·업무·SM | 기존 요청 순서→두 요청 | 한 요청→두 요청 | 같은 한 요청 Graph A/A | Native 예약 피크 |
|---|---:|---:|---:|---:|
| Granite 3.0 Conversation · 공유 | +4.21 ms (37/40) | +0.12 ms (28/40) | 0.00 ms | 3,458 MiB |
| Granite 3.1 ToolAgent · 공유 | +16.08 ms (39/40) | +2.91 ms (25/40) | −0.82 ms | 7,580 MiB |
| OLMoE ToolAgent · 공유 | +8.18 ms (31/40) | +0.20 ms (20/40) | −1.31 ms | 15,190 MiB |
| OLMoE ToolAgent · 96/32 | +6.00 ms (32/40) | +1.11 ms (22/40) | +1.99 ms | 15,190 MiB |
| OLMoE Conversation · 공유 | +7.20 ms (36/40) | −0.61 ms (19/40) | −1.60 ms | 15,342 MiB |

양수는 기존 요청의 두 번째 토큰을 CPU에 더 빨리 공개한 시간이다. 괄호는 쌍별 승수다. 동일 입력·제출 순서·반복의 시간 차이를 구한 뒤 중앙값을 냈다. Granite 3.1은 입력별 한 요청→두 요청 차이가 +5.31/+1.03 ms로 방향이 같았다. OLMoE의 두 요청 대 한 요청 차이는 A/A 변동 규모 안이거나 더 느렸다. OLMoE 96/32의 첫 기존 토큰에서는 두 입력의 CTA당 두 요청 대조가 +1.62/+1.19 ms, 동일 Graph 대조가 +0.24/−0.08 ms였다. 전체 경로의 개선은 두 요청의 레지스터 가중치 공유와 원래 호출을 묶는 효과를 포함한다. [지표별 차이와 할당 피크](summary.csv)

전체 1,000회에서 검증 플래그와 같은 기준 해시를 확인했다. 각 경로는 별도로 입력 A→B→A, 두 제출 순서에서 프리필·디코드의 FP16 logits, 유효 KV, 보호값과 CPU 토큰을 비교했다. 다중 Graph 보관 시 OLMoE의 단일 경로 상한 15,186/15,336 MiB에서는 캡처가 메모리 부족으로 실패했다. 상한을 각각 8 MiB 높이자 실측 예약 피크가 15,190/15,342 MiB에서 성공했다. 실패한 ToolAgent 96/32는 OOM 출력 후 정리가 멈춰, 해당 실험 프로세스만 종료했다. [실행 상태](status.csv) · [실패 단계](failures.csv)

- [Granite 3.0 Conversation](granite_conversation-all-all-3508.csv.gz)
- [Granite 3.1 ToolAgent](granite31_toolagent-all-all-7706.csv.gz)
- [OLMoE ToolAgent 전체 SM](toolagent-all-all-15194.csv.gz) · [OLMoE ToolAgent 96/32](toolagent-32-all-15194.csv.gz)
- [OLMoE Conversation](conversation-all-all-15344.csv.gz)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용하고 [커널을 빌드한다](../../README.ko.md). `bench_private_tail_wave MODEL CORPUS OUTPUT --scenario SCENARIO --policy control --dense-expert --native-cap-mib CAP --attention-order weight --decode-gemv-library LIBRARY --decode-gemv-tile 8 --gemv-paired all --blocks 10 --offsets 36864 94208`로 실행한다. SM 분할에는 `--decode-sms 32`를 추가한다. 시나리오별 상한은 실행 상태 표에 있다.
