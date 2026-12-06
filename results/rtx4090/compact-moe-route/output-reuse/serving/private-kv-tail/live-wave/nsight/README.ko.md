# 동시 서빙에서 준비·투영·병합 커널 시간

RTX 4090의 Nsight Systems 2024.4.2에서 Nsight 없이 실행한 [Granite](../granite/README.ko.md) 및 [같은 native 상한의 OLMoE](../phase-controls/README.ko.md)와 같은 프리필 길이, 기존 요청, GPU 제출 순서를 사용했다. 시나리오·정책별 독립 프로세스에서 두 입력과 두 순서를 한 번씩 재생했다. 48개 전체 재생의 GPU Graph ID는 CPU NVTX 범위의 CUDA Graph 호출과 correlation ID로 연결했다. 아래 시간은 각 4개 재생의 중앙값으로, 새 요청 끝에서 두 번째 레이어의 GPU 커널 합산 시간과 실제 시작부터 끝까지의 구간을 나타낸다.

| 경우·FC2 폭 | 준비 | FC1 | FC2 | 병합 | 전체 구간 |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 Conversation · 128 비임대 | 6.69 µs | 152.85 µs | 111.84 µs | 24.85 µs | 308.02 µs |
| Granite 3.0 Conversation · 256 조기 임대 | 6.93 µs | 207.44 µs | 79.57 µs | 14.35 µs | 315.31 µs |
| Granite 3.1 Conversation · 128 비임대 | 14.80 µs | 350.56 µs | 248.11 µs | 38.32 µs | 663.39 µs |
| Granite 3.1 Conversation · 256 조기 임대 | 8.51 µs | 478.70 µs | 239.58 µs | 21.23 µs | 760.96 µs |
| OLMoE Conversation · 128 비임대 | 10.38 µs | 2,251.94 µs | 693.92 µs | 48.03 µs | 3,626.68 µs |
| OLMoE Conversation · 256 조기 임대 | 9.68 µs | 1,747.44 µs | 609.05 µs | 31.93 µs | 2,425.91 µs |
| OLMoE Conversation · 2,048 비임대 | 72.21 µs | 1,732.67 µs | 527.15 µs | 28.40 µs | 2,727.59 µs |
| OLMoE ToolAgent · 128 비임대 | 8.54 µs | 1,300.43 µs | 943.42 µs | 98.69 µs | 2,845.32 µs |
| OLMoE ToolAgent · 256 조기 임대 | 5.25 µs | 1,191.23 µs | 568.85 µs | 23.38 µs | 1,795.63 µs |
| OLMoE ToolAgent · 2,048 비임대 | 63.63 µs | 1,818.66 µs | 507.25 µs | 29.34 µs | 2,478.98 µs |

Granite 3.0과 3.1에서 임대의 병합 단계는 42%와 45% 짧았고 FC1은 더 길었다. 같은 256열을 전체 스텝 이후에 실행하면 첫 디코드와의 전문가 커널 교차가 사라졌고, 전문가 단계 구간은 두 모델에서 각각 221.15 µs, 583.25 µs였다. 이 일정에서는 기존 토큰과 겹칠 기회도 줄어든다. OLMoE ToolAgent에서 두 번째 디코드와 전문가 커널의 실제 교차는 128열 비임대 2.64 ms, 2,048열 비임대 2.37 ms, 조기 임대 0 ms였다. 여기에는 패널 폭, 커널과 상대 스트림 일정의 효과가 함께 있다.

Graph는 각 실행에서 검증된 입력으로 재생했다. OLMoE는 15,336 또는 15,186 MiB 상한에 맞췄고 두 제출 순서에서 logits와 KV 정확성을 검사했다. Granite는 프리필 우선으로 logits와 KV를 검사했고 두 순서 모두에서 공개 토큰을 검증했다. [GPU 단계 288개](stages.csv) · [전문가 커널 1,120개](expert-kernels.csv) · [수집 상태](status.csv)

`e14bbce`에 [OLMoE](olmoe-profile.patch) 또는 [Granite](granite-profile.patch) 패치를 `git apply --unidiff-zero`로 적용한다. 각 결과 문서의 명령에 `--blocks 1 --nsight`를 주고 `nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node`로 수집한다. `nsys export --type=sqlite`로 변환한 뒤 `summarize_private_tail_wave STAGES.csv EXPERT_KERNELS.csv *.sqlite`를 실행한다.
