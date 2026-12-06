# 어휘 출력층 공유의 Nsight Systems 대조

RTX 4090에서 OLMoE ToolAgent 6요청은 프리필 96·디코드 32 SM에 분리하고, Granite 3.1 ToolAgent 8요청은 전체 SM을 공유했다. 실제 FP16 모델의 Q/K/V/O를 같은 두 요청 커스텀 경로로 고정했다. 디코드 어휘 출력층의 기존 호출, CTA당 한 요청 커스텀 경로, CTA당 네 요청이 계수를 공유하는 경로를 각각 프로파일했다. 두 입력과 두 제출 순서에서 총 24개 재생의 정확성 결과를 확인했다. [실행 상태](status.csv)

| 모델·조건 | 기존 / CTA당 한 요청 / CTA당 네 요청 어휘 출력층 | 기존 / 한 요청 / 네 요청 디코드 전문가 투영 | 기존 / 한 요청 / 네 요청 디코드 전문가 병합 |
|---|---:|---:|---:|
| OLMoE ToolAgent · 96/32 SM | 1.329 / 1.388 / 0.895 ms | 13.440 / 15.069 / 14.061 ms | 36.32 / 35.04 / 35.66 µs |
| Granite 3.1 ToolAgent · 전체 SM | 1.329 / 2.275 / 0.557 ms | 7.677 / 8.358 / 7.153 ms | 44.13 / 44.88 / 42.85 µs |

표는 기존 요청의 두 번째 토큰 Graph에서 분류한 GPU 커널 실행 시간의 합을 구한 뒤 중앙값을 낸 것이다. 어휘 출력층의 기존 6·8회 호출이 한 요청·네 요청 커스텀에서 모두 한 번으로 줄었다. 호출 수가 같은 두 커스텀 경로에서 네 요청 공유 쪽의 어휘 커널 합계가 줄었다. 전문가 커널의 호출 수와 코드 경로는 그대로이며, 시간에는 두 GPU 스트림의 간섭이 포함된다. [각 단계의 합계와 전체 구간](stages.csv.gz) · [중앙값](medians.csv)

- [OLMoE 커널별 원본](toolagent-kernels.csv.gz) · [Granite 3.1 커널별 원본](granite31_toolagent-kernels.csv.gz)
- [OLMoE 기존 호출](toolagent-baseline.csv) · [한 요청](toolagent-head1.csv) · [네 요청](toolagent-head4.csv)
- [Granite 3.1 기존 호출](granite31_toolagent-baseline.csv) · [한 요청](granite31_toolagent-head1.csv) · [네 요청](granite31_toolagent-head4.csv)

[전체 모델 대조](../README.ko.md)와 같은 패치·커널·옵션에 `--blocks 1 --nsight`를 지정했다. Nsight Systems 및 SQLite 추출 옵션은 [Q/K/V/O 단계별 대조](../../../serving/nsight/README.ko.md)와 같다.
