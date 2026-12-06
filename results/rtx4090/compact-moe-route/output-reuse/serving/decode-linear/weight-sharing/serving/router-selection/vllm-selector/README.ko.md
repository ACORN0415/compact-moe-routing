# 같은 FP16 라우터 점수에서 vLLM의 융합 선택 대조

RTX 4090에 설치된 vLLM 0.8.5·PyTorch 2.6.0·CUDA 12.4를 사용했다. 세 체크포인트의 실제 FP16 라우터 점수와 동률 입력을 [저장한 원본](../projection-controls/README.ko.md)에서 읽었다. 두 구현을 같은 프로세스에서 CUDA Graph로 재생했다. 기준은 같은 PyTorch 2.6에서의 외부 softmax와 top-k이며, 결과는 프로젝트의 PyTorch 2.14.1에서 기록한 ID와 확률 비트에 대조했다. Granite에서 vLLM은 전체 확률을 만든 뒤 선택 결과를 재정규화한다. OLMoE에는 전체 확률에서 바로 선택한다. 각 경로는 FP16 확률을 반환한다. [vLLM 구현](https://github.com/vllm-project/vllm/blob/v0.8.5/vllm/model_executor/layers/fused_moe/fused_moe.py#L825-L885)

| 실제 점수 | PyTorch 배치 선택 / vLLM 융합 | vLLM의 ID 집합 일치 | vLLM의 ID 순서와 확률 비트 일치 |
|---|---:|---:|---:|
| Granite 3.0 · 8요청 | 13.89 / 10.46 µs | 48/48 | 47/48 |
| Granite 3.1 · 8요청 | 14.08 / 14.04 µs | 48/48 | 45/48 |
| OLMoE · 6요청 | 12.73 / 8.76 µs | 36/36 | 36/36 |

점수 순서가 모두 동률인 입력에서 세 모델 모두 ID 집합은 같았고 ID 순서는 달랐다. 서로 다른 점수가 전체 softmax에서 같은 값으로 반올림되는 경계 입력에서는 Granite 두 모델에서 ID 집합이 달랐다. OLMoE의 같은 표본에서는 집합이 같고 순서가 달랐다. PyTorch 배치 선택의 표에 해당하는 실제·동률 입력은 프로젝트 참조와 일치했다. 같은 확률 비트라도 ID 순서가 달라지면 순차 FP32 FMA 병합의 연산 순서가 바뀐다. [폭·입력별 지연과 비트 일치](summary.csv) · [원본](raw.csv.gz)

측정 구간은 고정된 라우터 점수에서 ID와 확률을 만드는 부분이다. 실제 프리필·디코드 전체 지연은 [프로젝트의 대조](../README.ko.md)에 기록했다. vLLM 0.34.0의 [이전 RTX 3080 결과](../../../../../../../../../rtx3080/compact-moe-route/vllm/README.ko.md)는 top-k가 계산된 시점부터 전문가 출력을 비교한다.

같은 버전의 vLLM 환경에서 `python bench_vllm_router_selection.py FIXTURE.json.gz OUTPUT.csv`를 실행한다. 입력은 [Granite 3.0](../projection-controls/granite_conversation.selector.json.gz), [Granite 3.1](../projection-controls/granite31_toolagent.selector.json.gz), [OLMoE](../projection-controls/toolagent.selector.json.gz)다. [실행 코드](bench_vllm_router_selection.py) · [상태](status.csv)

[동일 프로세스의 정확한 융합 비교](exact-comparator/README.ko.md)는 이 외부 기준에 정확한 CUDA 선택기를 추가했다.
