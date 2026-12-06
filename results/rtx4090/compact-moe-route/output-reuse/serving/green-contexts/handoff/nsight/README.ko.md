# Nsight에서 실제로 바뀐 커널의 실행 자격

RTX 4090에서 각 조건을 네 번 프로파일했다. CPU NVTX 범위와 Graph launch의 correlation ID를 연결하여 각 GPU 커널의 Green Context ID를 수집했다. 프리필과 첫 디코드를 분리한 조건에서 각 커널은 서로 다른 Green Context ID 2·3에서 실행됐다. 두 번째 디코드를 전체 SM으로 옮긴 조건에서는 해당 커널이 기본 context에 속했다. 두 디코드를 모두 전체 SM으로 실행한 비대칭 대조도 동일한 배치와 토큰 수를 유지했다.

| 시나리오·정책 | 첫 디코드 / 두 번째 디코드 Green Context ID | 두 번째 디코드 커널 구간 | B2와 프리필 전문가 커널의 실제 교차 |
|---|---:|---:|---:|
| Granite Conversation · 고정 파티션 | 3 / 3 | 22.06 ms | 0.00 ms |
| Granite Conversation · 프리필 완료 후 전체 SM | 3 / 0 | 21.82 ms | 0.00 ms |
| Granite Conversation · 두 디코드 전체 SM | 0 / 0 | 20.16 ms | 0.00 ms |
| OLMoE ToolAgent · 고정 파티션 | 3 / 3 | 39.41 ms | 2.46 ms |
| OLMoE ToolAgent · 전체 SM 즉시 | 3 / 0 | 39.51 ms | 2.96 ms |
| OLMoE ToolAgent · 프리필 완료 후 전체 SM | 3 / 0 | 31.16 ms | 0.00 ms |
| OLMoE ToolAgent · 두 디코드 전체 SM | 0 / 0 | 44.02 ms | 2.30 ms |

구간 및 교차는 네 Nsight 실행의 중앙값이다. OLMoE에서 프리필 완료를 기다리면 두 번째 디코드 GPU 구간은 줄지만 시작을 늦춘다. 대기와 첫 토큰 사이의 절충은 프로파일러 없는 [짝지은 실행](../README.ko.md)의 CPU 시각으로 비교했다. 40개 프로파일 재생에서 공개 토큰이 일치했고, 두 GPU 제출 순서의 검증에서 FP16 logits와 유효 KV의 해시도 각각 기준과 일치했다. [Graph 단계 원본](stages.csv) · [프리필 전문가 커널 원본](expert-kernels.csv) · [프로파일 상태](status.csv)

상위 폴더의 패치를 적용한 뒤 시나리오별 상한과 `--blocks 1 --nsight`를 사용한다. 전체 공유는 SM 옵션 생략, 고정 파티션 및 두 인계 방식은 `--decode-sms 32 --handoff partition|full_now|full_after_a`, 비대칭은 `--decode-sms 32 --asymmetric-decode`로 실행한다. [기존 Nsight 명령](../../../private-kv-tail/live-wave/nsight/README.ko.md)의 수집·내보내기 명령과 `summarize_private_tail_wave`를 사용했다.
