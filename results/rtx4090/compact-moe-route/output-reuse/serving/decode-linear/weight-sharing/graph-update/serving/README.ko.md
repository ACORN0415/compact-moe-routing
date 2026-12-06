# 전체 모델의 단일 CUDA Graph 커널 교체 대조

실제 Granite 3.0·Granite 3.1·OLMoE FP16의 동시 프리필·디코드에서 기존 요청의 디코드 Graph를 단계당 한 번만 캡처했다. 같은 실행 Graph에서 해당 커널 함수와 CTA 그리드를 바꿨다. Q/K/V/O를 바꿀 때는 CTA당 한 요청과 두 요청을, 어휘 출력층을 바꿀 때는 CTA당 한 요청과 네 요청을 비교했다. 원래 물리 주소와 커널 인자를 유지했고, 어휘 출력층 대조의 Q/K/V/O는 두 요청으로 고정했다.

| 모델·업무·SM / 바꾼 연산 | 두 번째 토큰 단축 | 같은 경로 A/A | 교체 CPU 시간 | 교체 비용을 포함한 단축 | 재생 예약 피크 |
|---|---:|---:|---:|---:|---:|
| OLMoE ToolAgent · 96/32 / 어휘 출력층 | +1.02 ms (23/40) | +1.13 ms | 2.35 ms | −1.25 ms | 15,186 MiB |
| OLMoE Conversation · 공유 / 어휘 출력층 | +2.52 ms (27/40) | +0.02 ms | 3.28 ms | −0.69 ms | 15,336 MiB |
| Granite 3.0 Conversation · 공유 / 어휘 출력층 | +2.02 ms (32/40) | +0.03 ms | 3.75 ms | −1.73 ms | 3,454 MiB |
| Granite 3.1 ToolAgent · 공유 / 어휘 출력층 | +5.17 ms (30/40) | −0.09 ms | 5.07 ms | −0.95 ms | 7,576 MiB |
| OLMoE ToolAgent · 96/32 / Q/K/V/O | +2.01 ms (23/40) | −4.26 ms | 2.84 ms | −0.83 ms | 15,186 MiB |
| OLMoE Conversation · 공유 / Q/K/V/O | +0.95 ms (25/40) | −0.22 ms | 3.81 ms | −3.13 ms | 15,336 MiB |
| Granite 3.0 Conversation · 공유 / Q/K/V/O | +0.11 ms (21/40) | +0.08 ms | 4.45 ms | −4.69 ms | 3,452 MiB |
| Granite 3.1 ToolAgent · 공유 / Q/K/V/O | −0.32 ms (18/40) | −0.02 ms | 5.93 ms | −7.00 ms | 7,574 MiB |

두 입력과 두 제출 순서에서 같은 반복의 CPU 공개 시간 차이를 구했다. 각 열은 중앙값이다. 교체 비용을 포함한 열에서는 경로마다 CUDA Graph를 다시 스캔하고 함수와 그리드를 바꾸는 시간을 새 경로의 제출 전 비용에 넣었다. 기존 고정 경로에는 교체 비용을 넣지 않았다. 이 구현에서는 여덟 조건 모두 교체 시간이 포함된 중앙값이 늘었다. 표의 메모리는 PyTorch native 예약량이다. [모든 CPU 지표와 교체 비용](summary.csv)

검증 시 각 디코드의 FP16 logits를 NaN으로 덮은 뒤 A→B→A로 입력을 바꾸고, 전체 logits·토큰·유효 KV와 보호값을 원래 모델과 비교했다. 960개 타이밍 재생은 모두 해당 검증과 같은 그래프에서 실행했다. 네 어휘 대조와 네 Q/K/V/O 대조가 지정한 상한에서 실행됐다. [실행 상태](status.csv)

- [OLMoE ToolAgent 어휘](toolagent-32-head-15186.csv.gz) · [Q/K/V/O](toolagent-32-attention-15186.csv.gz)
- [OLMoE Conversation 어휘](conversation-all-head-15336.csv.gz) · [Q/K/V/O](conversation-all-attention-15336.csv.gz)
- [Granite 3.0 어휘](granite_conversation-all-head-3508.csv.gz) · [Q/K/V/O](granite_conversation-all-attention-3508.csv.gz)
- [Granite 3.1 어휘](granite31_toolagent-all-head-7706.csv.gz) · [Q/K/V/O](granite31_toolagent-all-attention-7706.csv.gz)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용하고 [드라이버 API를 함께 링크한다](../README.ko.md). [어휘 출력층의 전체 모델 대조](../../head/serving/README.ko.md)와 같은 옵션에서 `--blocks 10`과 `--retarget-gemv head|attention`을 사용한다. `--gemv-paired` 및 `--decode-head-rows`는 생략한다.
