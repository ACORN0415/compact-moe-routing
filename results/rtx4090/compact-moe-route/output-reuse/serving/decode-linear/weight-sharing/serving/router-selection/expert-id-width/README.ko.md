# 디코드 전문가 ID의 Int64·UInt8 대조

RTX 4090에서 같은 FP16 라우터 점수와 15단계 정렬, 전문가 배정 순서, 슬롯 전문가 타일을 유지했다. 선택기의 마지막 쓰기와 FC1·FC2의 ID 읽기만 Int64에서 UInt8로 바꿨다. 읽은 ID는 주소 계산 전에 Int32로 확장한다. FP16 확률과 병합은 같다. 작은 전문가 ID를 저장하는 선례로 vLLM의 라우팅 기록과 FlashInfer의 실행용 점수·ID 구조가 있다. [vLLM 라우팅 기록](https://docs.vllm.ai/en/latest/training/rollout_artifacts/routed_experts/) · [FlashInfer 라우팅 구조](https://raw.githubusercontent.com/flashinfer-ai/flashinfer/main/include/flashinfer/trtllm/fused_moe/RoutingKernel.h)

| 모델 | 레이어당 ID와 확률 · Int64 → UInt8 | Native 예약 피크 | 재생 추가 할당 | B2 CPU 단축 · UInt8 | 같은 Int64 Graph A/A |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 · 8행 | 640 → 192 B | 3,454 MiB | 512 B | 0.063 ms · 13/24 | 0.230 ms |
| Granite 3.1 · 8행 | 640 → 192 B | 7,574 MiB | 512 B | 0.599 ms · 14/24 | 1.423 ms |
| OLMoE · 6행 | 480 → 144 B | 15,186 MiB | 512 B | 5.150 ms · 17/24 | 5.422 ms |

메타데이터 텐서의 논리 크기는 70% 줄었다. 모델별로 native 할당·예약 피크와 재생 추가 할당은 모든 경로가 같았다. NVML은 세 경로를 같이 올린 프로세스의 피크를 기록했다. 어떤 모델에서도 UInt8의 두 번째 토큰 공개 차이가 같은 Int64 Graph의 A/A 변동보다 크지 않았다. Nsight에서 B2 선택 커널 시간 합은 46.96→46.70, 69.20→67.47, 41.90→41.50 µs였고 전문가 병합의 호출 수는 같았다. [대응 시간](pairs.csv) · [메모리](memory.csv) · [NVML](nvml-samples.csv.gz) · [단계별 프로파일](profile-summary.csv) · [커널 원본](kernels.csv.gz)

모델별 실제 점수와 동률 입력 756행에서 두 폭의 전문가 순서와 확률 비트가 일치했다. 256 전문가와 top-7을 사용한 합성 경계에서 ID 127·128·254·255와 패딩을 함께 검증했다. 유효 ID 255와 마스킹 위치를 구분하며 세 슬롯 경로의 FC1, FC2, 병합은 바뀐 입력으로 A→B→A를 재생할 때 일치했다. 전체 모델은 별도 A→B→A에서 로짓·토큰·KV·보호값 지문을 검증했고, 타이밍 216회와 프로파일 36회에서 기준 토큰을 확인했다. [폭별 검증](exact.csv.gz) · [전체 모델 원본](waves.csv.gz) · [프로파일 재생](profile.csv.gz) · [실행 상태](status.csv)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용한다. 패치에 든 `experiments/compact_moe_route/exact_router_selection.cu`를 [기존 선택기](../fused-exact/README.ko.md)와 같은 NVCC 옵션으로 빌드한 뒤 [앞선 동시 실행](../fused-serving/README.ko.md)에서 `--gemv-paired router-width --blocks 6`을 사용한다. [실험 코드](experiment.patch)
