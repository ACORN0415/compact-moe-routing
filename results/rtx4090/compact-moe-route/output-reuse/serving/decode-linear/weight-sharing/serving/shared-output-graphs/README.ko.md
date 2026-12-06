# 원래 예약 상한에서 어휘 출력층을 바꾼 교차 대조

OLMoE에서 기존 요청의 첫 번째와 두 번째 디코드에 FP16 출력 저장소를 각각 하나씩 만들었다. 동시에 재생하지 않는 비교 경로가 두 저장소를 공유한다. 각 경로는 원래 전체 어휘 출력을 저장소에 쓰고, 다음 경로를 재생하기 전에 GPU 및 CPU 토큰 복사가 끝났는지 확인한다. 두 출력 단계는 별도 할당하고 단일 요청 cuBLAS는 한 요청의 logits가 완성되면 바로 복사한다. 저장소의 논리 크기는 ToolAgent 1,207,296 B, Conversation 1,609,728 B였다. PyTorch와 vLLM에도 상호 배타적인 Graph의 풀 공유 선례가 있다. 여기서는 그래프 여러 개를 원래 메모리 상한 안에서 비교하기 위해 디코드 출력의 수명을 맞췄다. [PyTorch CUDA Graph 메모리 문서](https://docs.pytorch.org/docs/2.15/notes/cuda.html#sharing-memory-across-captures)

| OLMoE 조건 | 원래 어휘 출력층→네 요청 공유 | 한 요청 커스텀→네 요청 공유 | 동일 원래 Graph A/A | 캡처·재생 예약 피크 |
|---|---:|---:|---:|---:|
| ToolAgent · 96/32 SM | +3.93 ms (27/40) | +3.32 ms (24/40) | −0.22 ms | 15,186 MiB |
| Conversation · 전체 SM | +1.47 ms (28/40) | +2.33 ms (32/40) | −0.32 ms | 15,336 MiB |

양수는 기존 요청의 두 번째 토큰을 CPU에 빨리 공개한 시간이다. 같은 입력·제출 순서·반복의 차이에서 중앙값을 구했다. 네 요청 출력층과 기준 경로의 Q/K/V/O는 같은 두 요청 커스텀 커널을 사용했다. [앞 교차 실험](../../head/serving/README.ko.md)에서는 출력 저장소를 각각 가졌고 OLMoE의 단일 경로 상한에서 비교 Graph를 모두 캡처할 수 없었다. 단계별 출력 저장소를 공유한 위 대조에서는 두 조건 모두 원래 상한에서 가능했다. [ToolAgent 원본](bank-toolagent-head-15186.csv.gz) · [Conversation 원본](bank-conversation-head-15336.csv.gz)

동일 저장소에서 Q/K/V/O만 바꾼 경우에도 기존 호출 대비 두 요청 커스텀 방식의 두 번째 토큰 단축은 ToolAgent +4.64 ms, Conversation +8.24 ms였다. CTA당 한 요청 커스텀 대비로는 각각 −0.21 ms와 −0.07 ms였다. [ToolAgent 투영 원본](bank-toolagent-all-15186.csv.gz) · [Conversation 투영 원본](bank-conversation-all-15336.csv.gz)

별도 방식에서는 기존 cuBLAS 어휘 Graph를 디코드 스텝당 한 번만 캡처하고 Q/K/V/O 경로들이 그 Graph에 최종 hidden을 넘겼다. OLMoE ToolAgent와 Conversation의 중간 전달 버퍼는 48 KiB와 64 KiB였다. 두 조건 모두 원래 상한에서는 캡처가 메모리 부족으로 끝났으며, 2 MiB 높이면 실행됐다. 기존 Q/K/V/O 호출 대비 두 요청 커스텀의 두 번째 토큰은 ToolAgent +4.44 ms, Conversation +8.75 ms, Granite 3.1 ToolAgent +11.41 ms 단축됐고, 해당 예약 피크는 15,188·15,338·7,576 MiB였다. 어휘 Graph를 두 번 별도 실행하는 비용도 이 지연에 들어 있다. [실패 단계](failures.csv) · [ToolAgent Graph](head-graph-toolagent-15188.csv.gz) · [Conversation Graph](head-graph-conversation-15338.csv.gz) · [Granite 3.1 Graph](head-graph-granite31_toolagent-7706.csv.gz)

각 경로의 두 제출 순서에서 A→B→A의 FP16 logits, 토큰과 전체 유효 KV 및 보호값을 검사했다. 타이밍 1,320회에서 주소·기준 해시와 토큰을 확인했다. [지표별 쌍 차이와 native 할당·예약량](summary.csv)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용한다. [기존 어휘 대조](../../head/serving/README.ko.md)와 같은 인자에 `--blocks 10 --share-decode-logits split`을 붙인다. Q/K/V/O 대조는 `--gemv-paired all --offsets 36864 94208`을 사용하고, 어휘 출력층 대조는 `--gemv-paired head --offsets 122880 192512`를 사용한다. 별도 어휘 Graph 대조는 `--share-decode-logits split` 대신 `--share-vocabulary-graphs`를 사용하며, Q/K/V/O 대조의 오프셋을 유지한다. [출력 저장소 실행 상태](bank-status.csv) · [공통 어휘 Graph 실행 상태](head-graph-status.csv)
