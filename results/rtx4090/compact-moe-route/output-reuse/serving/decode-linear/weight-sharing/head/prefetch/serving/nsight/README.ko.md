# 계수 선행 로드의 Nsight Systems 대조

RTX 4090에서 세 서빙 조건을 사용해 한 프로세스의 CUDA Graph 다섯 경로를 교차 재생했다. Q/K/V/O는 CTA당 두 요청으로 고정했다. 어휘층은 기존 cuBLAS, 4행, 명시적 1회 로드 8행, 선행 로드 8행 및 같은 4행 Graph 재사용을 비교했다. 모델·경로마다 두 입력과 두 제출 순서에 걸친 4회, 전체 60회 재생에서 CPU 토큰, FP16 로짓과 KV 확인을 통과했다. [실행 상태](status.csv) · [OLMoE ToolAgent](toolagent.csv.gz) · [OLMoE Conversation](conversation.csv.gz) · [Granite 3.1 ToolAgent](granite31_toolagent.csv.gz)

| RTX 4090 조건 | 두 어휘층 실행의 커널 시간 중앙값 · 기존 / 4행 / 8행 1회 / 8행 선행 | 8행 1회 → 8행 선행 쌍별 어휘층 단축 | 같은 4행 재생의 쌍별 차이 | 8행 1회 → 8행 선행 쌍별 전문가 병합 단축 |
|---|---:|---:|---:|---:|
| OLMoE ToolAgent · 디코드 32 SM | 3.450 / 2.304 / 1.876 / 2.397 ms | −315.87 µs · 0/4 | −762.47 µs | −3.87 µs |
| OLMoE Conversation · 전체 SM | 3.533 / 1.620 / 0.820 / 0.671 ms | +172.46 µs · 4/4 | −32.08 µs | −7.54 µs |
| Granite 3.1 ToolAgent · 전체 SM | 2.970 / 1.148 / 0.624 / 0.796 ms | −172.40 µs · 0/4 | −16.08 µs | +21.23 µs |

양수는 시간이 줄었음을 뜻한다. 선행 로드 경로는 어휘층만 바꾼다. 병합은 같은 구현이 실행되어 같은 스트림의 시간이라도 동시 프리필과 겹치는 시각에 따라 달라졌다. 각 값을 두 디코드 스텝의 해당 커널 시간 합으로 계산했다. 프로파일 실행의 CPU 공개 지연도 원본에 기록했으며, 4쌍의 CPU 결과는 [프로파일 없이 측정한 전체 모델 대조](../README.ko.md)와 함께 해석한다. [대응 차이](paired.csv) · [단계별 GPU 시간](stages.csv.gz)

두 8행 경로 모두 각 모델의 어휘층에서 그리드 X와 Y, 블록 폭이 같았다. OLMoE에서 X=12,576·Y=1·블록 64, Granite 3.1에서 X=12,289·Y=1·블록 32였다. 1회와 선행 경로의 실제 커널 심볼은 서로 다른 로드 정책을 나타냈고, 스레드당 레지스터는 각각 56→52(OLMoE), 56→48(Granite 3.1)이었다. [Nsight 커널 심볼, 그리드, 스트림](kernels.csv.gz)

[전체 모델 패치](../experiment.patch)에 [프로파일 패치](profile.patch)를 적용한다. 기존 명령에 `--blocks 1 --offsets 122880 192512 --gemv-paired prefetch --share-decode-logits split --nsight`를 사용한다. `nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node`로 캡처한 뒤 SQLite로 내보낸다. 같은 접두어의 검증 CSV와 SQLite를 `summarize_decode_projection_trace`에 전달하면 NVTX 범위와 실제 실행을 연결한다.
