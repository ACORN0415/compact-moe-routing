# 8요청 어휘 출력층의 가중치 로드 대조를 전체 모델에서 실행

세 실제 FP16 모델에서 기존 요청 여덟 개의 디코드와 새 요청의 프리필을 함께 실행했다. Q/K/V/O는 모두 같은 두 요청 커스텀 설정이다. 어휘 출력층은 기존 호출, 기존 8행 커스텀, 명시적 가중치 1회 로드, 같은 그리드에서 요청별 명시적 로드, 그리고 같은 기존 8행 Graph A/A를 교차했다. CUDA Graph는 같은 주소를 두 입력으로 A→B→A 재생해 전체 FP16 logits·토큰·KV와 보호값을 확인했다. 타이밍 원본은 672회다.

| 모델 · 업무 | 기존 어휘→명시적 1회 로드 | 기존 8행→명시적 1회 로드 | 요청별 로드→명시적 1회 로드 | 기존 8행 A/A | 교차 대조 예약 피크 |
|---|---:|---:|---:|---:|---:|
| OLMoE · Conversation | +4.01 ms (28/32) | +0.39 ms (18/32) | +1.54 ms (20/32) | −0.34 ms | 15,342 MiB |
| Granite 3.0 · Conversation | +1.42 ms (24/32) | +0.45 ms (25/32) | +0.42 ms (22/32) | +0.30 ms | 3,458 MiB |
| Granite 3.1 · ToolAgent | +1.75 ms (18/32) | +2.07 ms (22/32) | +1.14 ms (18/32) | +2.91 ms | 7,580 MiB |

양수는 기존 요청의 두 번째 토큰 단축이며, 동일 입력·제출 순서·반복의 차이에서 중앙값을 계산했다. 원래 어휘 호출에서 커스텀 경로로 바꾼 전체 효과가 확인됐다. 기존 8행 커널을 명시적 로드로 바꾸는 효과는 OLMoE와 Granite 3.0에서 0.5 ms 이내였고, Granite 3.1에서는 A/A 시간 차이가 더 컸다. [교차 대조 집계](paired-summary.csv)

기존 8행과 명시적 1회 로드의 개별 프로세스 비교는 두 경로에서 시나리오별 예약 피크가 같았다. OLMoE는 두 번째 토큰 88.89→88.29 ms와 15,336 MiB였다. [독립 대조](independent-summary.csv) · [실행 상태](status.csv)

- [OLMoE 교차 원본](conversation-paired-15352.csv.gz) · [기존 8행](conversation-regular8-15336.csv.gz) · [명시적 1회 로드](conversation-explicit8-15336.csv.gz)
- [Granite 3.0 교차 원본](granite_conversation-paired-3508.csv.gz) · [기존 8행](granite_conversation-regular8-3508.csv.gz) · [명시적 1회 로드](granite_conversation-explicit8-3508.csv.gz)
- [Granite 3.1 교차 원본](granite31_toolagent-paired-7706.csv.gz) · [기존 8행](granite31_toolagent-regular8-7706.csv.gz) · [명시적 1회 로드](granite31_toolagent-explicit8-7706.csv.gz)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용하고 [기존 어휘층 비교](../../serving/README.ko.md)의 공통 인자를 사용한다. 개별 비교는 `--decode-head-rows 8`에 `--decode-head-load once`를 추가해 명시적 경로를 고른다. 같은 프로세스 교차는 `--gemv-paired head8-load`를 사용한다.
