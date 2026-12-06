# Nsight Systems의 디코드 투영과 전문가 병합

RTX 4090에서 네 투영 경로를 각각 프로파일했다. 같은 두 입력에서 프리필 우선·디코드 우선 제출을 한 번씩 실행했고, 총 48개 타이밍 행의 FP16 검증이 통과했다. Granite 3.0·3.1은 SM을 공유하고, OLMoE ToolAgent는 프리필 96·디코드 32 SM을 사용했다. OLMoE의 각 커널에서 Green Context 식별자는 프리필 2, 디코드 3이었다. 두 Granite의 커널은 기본 컨텍스트에서 실행됐다. [실행 상태](status.csv) · [6개 CUDA Graph 단계와 커널 합계](stages.csv.gz)

| 모델·조건 | 기존 / CTA당 한 요청 / CTA당 두 요청의 Q/K/V/O | 기존 / 한 요청 / 두 요청의 디코드 전문가 투영 | 기존 / 한 요청 / 두 요청의 디코드 병합 |
|---|---:|---:|---:|
| Granite 3.0 Conversation · 공유 | 2.513 / 0.504 / 0.411 ms | 3.474 / 3.104 / 3.100 ms | 28.26 / 28.38 / 28.43 µs |
| Granite 3.1 ToolAgent · 공유 | 5.380 / 1.249 / 1.939 ms | 7.264 / 8.536 / 7.780 ms | 39.23 / 43.49 / 43.36 µs |
| OLMoE ToolAgent · 96/32 | 5.549 / 3.583 / 2.833 ms | 12.458 / 15.988 / 13.352 ms | 29.19 / 30.53 / 35.12 µs |

표는 기존 요청 두 번째 토큰의 Graph에서 각 단계의 커널 실행 시간 합을 구한 뒤 중앙값을 낸 것이다. Granite 3.0의 Q/K/V/O 호출은 768→96개, Granite 3.1은 1,024→128개, OLMoE는 384→64개였다. CTA당 한 요청과 두 요청 사이 호출 수는 같다. 두 요청 경로에서 Granite 3.1의 Q/K/V/O는 한 요청 경로보다 길었으며, OLMoE와 Granite 3.0에서는 짧았다. 전문가 투영과 병합의 호출 수와 코드는 각 모델 안에서 동일했다. 디코드 병합 커널 시간은 두 요청 경로에서 세 조건 모두 소폭 증가했다. 프리필의 별도 전문가 병합은 Granite 3.0 3.76→4.32 µs, Granite 3.1 8.22→60.06 µs, OLMoE 42.22→25.74 µs로 방향이 달랐다. 동시 실행의 영향을 포함한 프로파일이다. 병합 속도 개선의 근거는 [별도 출력 공간 재사용 실험](../../../../private-kv-tail/live-wave/README.ko.md)에서 확인할 수 있다. [모든 경로의 중앙값](medians.csv)

- [Granite 3.0 커널별 원본](granite_conversation-kernels.csv.gz) · [Granite 3.1 커널별 원본](granite31_toolagent-kernels.csv.gz) · [OLMoE 커널별 원본](toolagent-kernels.csv.gz)
- [Granite 3.0 실행 상태와 타이밍](granite_conversation-request.csv) · [Granite 3.1 실행 상태와 타이밍](granite31_toolagent-request.csv) · [OLMoE 실행 상태와 타이밍](toolagent-request.csv)

[교차 실험의 패치](../paired/experiment.patch)를 적용한 `bench_private_tail_wave`를 각 경로마다 독립 프로세스에서 `--blocks 1 --offsets 36864 94208 --nsight`로 실행했다. 기존 호출과 원래 가중치 순서는 라이브러리 인자 없이 각각 `--attention-order request`, `--attention-order weight`를 사용했다. 커스텀 경로는 가중치 순서에 `--decode-gemv-library LIBRARY --decode-gemv-rows 1|2 --decode-gemv-tile 8`을 추가했다. 캡처는 Nsight Systems 2024.4.2의 `--capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node`를 사용했다. SQLite로 내보낸 후 `python -m experiments.compact_moe_route.summarize_decode_projection_trace STAGES.csv KERNELS.csv PROFILE.sqlite ...`로 각 Graph의 대응 커널을 확인한다.
