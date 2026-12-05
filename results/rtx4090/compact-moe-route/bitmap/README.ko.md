# FC1과 병합이 직접 읽는 양방향 비트맵 라우팅

[후속 병합 지연 실험](COMBINE.ko.md)

이 실험은 실제 top-k 배정을 유지한 채, 전문가 순서의 token ID 배열과 토큰 순서의 inverse 배열을 모두 없애는 경로를 검증한다. 32토큰마다 전문가별 membership 비트맵을 만들고, 각 워드보다 앞선 전문가 행 수를 절대 prefix로 저장한다. token-choice top-k의 한 토큰 내 전문가 ID가 서로 다르다는 성질을 사용한다.

- **FC1은 select를 사용한다.** 전문가와 expert-major 행 번호를 받아 prefix 배열에서 그 행이 속한 마지막 워드를 찾고, 워드에서 해당 번째 set bit의 위치를 구한다. NVIDIA SM89에서 `fns.b32`를 사용한다. 기존 gather GEMM과 같은 expert-major 행 순서와 GEMM 타일을 유지한다. [PTX fns](https://docs.nvidia.com/cuda/parallel-thread-execution/#integer-arithmetic-instructions-fns)
- **병합은 rank를 사용한다.** 원래 토큰과 top-k 슬롯의 전문가 ID로 prefix와 워드를 읽고, 토큰보다 앞선 비트의 개수를 더해 FC2의 행을 구한다. 원래 슬롯 순서의 FP32 가중 합산과 FP16 출력 경계를 유지한다.
- **공통 대조군**으로 프로젝트 혼합 폭 안정 정렬, 같은 비트맵을 만든 뒤 명시적 배열 두 개를 생성하는 경로, gather만 남기고 병합을 implicit 처리하는 경로, 두 방향을 모두 implicit 처리하는 경로를 사용했다. 모든 경로에 같은 down GEMM을 사용했다.
- **선행 구현 대조군**은 고정 리비전 `dd1bbc52b34d202dfe5ffea1e04fb16166c5c04e`의 Triton `SortTokens`다. 이 구현은 bitmatrix와 32토큰 partial histogram을 사용하며 gather/scatter 배열, 재정렬한 가중치와 GEMM 스케줄 데이터도 만든다. 측정에서는 실제 top-k ID·가중치를 건네고, 반환한 gather/scatter와 오프셋을 프로젝트 GEMM·병합에 연결했다. `triton_ready`에서는 토큰 비트맵과 Int16 ID를 미리 준비해 두고 `SortTokens`부터 측정했다. 표의 반환 메타데이터 바이트에는 프로젝트 소비자에 건넨 배열만 포함했다. 해당 단계의 피크 측정에는 원본 API의 임시 배열과 프로젝트 변환 할당이 포함된다. [Triton SortTokens](https://github.com/triton-lang/triton/blob/dd1bbc52b34d202dfe5ffea1e04fb16166c5c04e/python/triton_kernels/triton_kernels/routing.py#L85-L158)

Triton과 Transformer Engine에 이미 라우팅 비트맵이 있고, vLLM의 소형 디코드에서도 비트 개수로 전문가 슬롯을 정한다. 여기서 검증하는 차이는 **같은 다중 워드 인덱스를 Dense FP16 MoE 프리필의 FC1과 순서 고정 병합에서 끝까지 읽어, 두 순열을 실체화하는 쓰기를 없애는 것**이다. bitmap과 rank/select 자체에는 희소 행렬 분야 선례가 있다. [Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/features/mixture_of_experts/mixture_of_experts.html) · [vLLM 전문 디코드 라우팅](https://docs.vllm.ai/en/latest/api/vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_route_cute/) · [bitmap 기반 GPU 희소 행렬 곱](https://doi.org/10.1016/j.compeleceng.2020.106848)

## 측정 범위

RTX 4090, PyTorch 2.14.1+cu126, Triton 3.8.0, Transformers 5.20.2. 기존 Granite·OLMoE 체크포인트의 FP16 실제 가중치, WikiText 두 구간, 처음·중간·마지막 레이어를 사용했다. 토큰 수 및 모델당 6쌍이다. 단계별 지연은 무작위 교차 순서로 16회 CUDA Graph 재실행을 7묶음 측정했다. 준비와 병합뿐 아니라 두 GEMM을 포함한 전체 전문가 경로를 별도로 캡처했다. 추가 피크는 워밍업한 그래프 밖 호출에서 PyTorch의 호출 직전 할당량을 빼서 구했다. 전체 모델은 같은 배치 1 입력으로 KV 캐시를 생성하는 프리필을 측정했다. GPU는 다른 작업과 공유했다.

라우팅 배열을 비교할 수 있는 경로는 기존 안정 정렬과 같은 배열 값을 검증했다. 양방향 비트맵은 FC1/FC2 결과, 병합 출력, 전체 전문가 출력을 비트 단위로 검증했다. 32토큰 정렬 경계를 걸치는 길이, 8,192토큰, 65,536배정에서의 prefix 폭 승격도 검증했다. 실험용 구현은 길이 8,192 이하, 전문가 수 128 이하, 워드 수 × 전문가 수 16,384 이하를 지원한다. 중복 전문가 선택이나 무효 ID를 허용하는 라우터에서는 이 표현의 전제가 성립하지 않는다.

## 2,048토큰 실제 레이어

준비·FC1/FC2·병합·전체 수치는 각각 독립 측정의 중앙값이므로 합계에 차이가 날 수 있다. 모든 경로의 메타데이터 숫자에서 공통 router ID와 확률 텐서는 뺐다. 양방향 비트맵 병합은 기존 ID를 다시 읽으므로, 실제 배포에서 ID를 언제 해제하는지는 별도로 고려해야 한다.

| 모델 | 경로 | 메타데이터 (B) | 준비 추가 피크 (B) | 준비 (µs) | 병합 (µs) | 전문가 전체 (µs) |
|---|---|---:|---:|---:|---:|---:|
| Granite | 혼합 폭 안정 정렬 | 65,664 | 677,376 | 54.18 | 8.90 | 454.05 |
| Granite | Triton, 비트맵 미리 구성 | 131,200 | 233,984 | 8.00 | 8.89 | 400.94 |
| Granite | 같은 비트맵, 두 배열 명시화 | 65,664 | 78,336 | 4.70 | 8.84 | 403.10 |
| Granite | 양방향 비트맵 | 12,416 | 12,800 | 3.12 | 10.82 | 410.81 |
| OLMoE | 혼합 폭 안정 정렬 | 65,792 | 677,376 | 52.54 | 32.72 | 2,146.75 |
| OLMoE | Triton, 비트맵 미리 구성 | 131,328 | 233,984 | 7.90 | 37.47 | 1,983.07 |
| OLMoE | 같은 비트맵, 두 배열 명시화 | 65,792 | 90,624 | 5.02 | 39.10 | 2,111.81 |
| OLMoE | 양방향 비트맵 | 24,832 | 25,088 | 3.33 | 26.62 | 2,133.94 |

명시적 배열을 만드는 같은 비트맵 경로를 기준으로도, 양방향 비트맵은 저장량을 **Granite 81.1%, OLMoE 62.3%** 줄였고 준비 시간을 각각 **33.7%, 33.7%** 줄였다. 미리 비트맵을 준 upstream Triton보다 준비는 약 2.4~2.6배 빨랐다. 전체 전문가 지연에서는 upstream 대비 일관된 우위가 관측되지 않았다. 1토큰에서는 메타데이터가 Granite 152 → 320 B, OLMoE 280 → 640 B로 늘고 기존 소형 정렬이 더 빨랐다. [Granite 레이어 CSV](granite-upstream.csv) · [OLMoE 레이어 CSV](olmoe-upstream.csv) · [Granite 첫 실행](granite-bidir.csv) · [OLMoE 첫 실행](olmoe-bidir.csv)

## 반복 결과와 손해가 나는 조건

동일한 2,048토큰 입력에서 병합의 열 타일을 128·256·512·1,024로 바꿔 비트맵 조회 비용을 확인했다. Granite의 1,024열 비트맵 병합은 9.24 µs였다. 256열 비트맵은 10.62 µs, 기존 256열 명시적 병합은 8.69 µs였다. 이 실행의 전체 전문가 지연은 1,024열 비트맵 399.93 µs, 같은 비트맵의 명시 배열 경로 400.51 µs였다. OLMoE는 반복별 산포가 커서 타일 선택으로 전체 전문가 시간이 일관되게 좋아졌다고 판단하기 어렵다. 이 타일 조정은 탐색 실험이며 아래 모델 측정은 기본 256열을 사용했다. [Granite 타일 탐색](granite-combine-sweep.csv) · [OLMoE 타일 탐색](olmoe-combine-sweep.csv)

prefix가 UInt16일 때 인덱스의 논리적 크기는 (6 E \lceil T/32 \rceil + 4E) B다. 두 배열이 UInt16인 일반 혼합 폭은 (4Tk + 4E) B다. 따라서 큰 입력에서는 전문가 수 대비 top-k가 작아질수록 dense membership 비트맵의 비용이 커진다. 합성 균등 토큰 배정의 2,048토큰·64전문가·top-2에서는 16,640 → 24,832 B로 **49.2% 증가**했다. 8,192토큰·64전문가·top-8에서는 prefix를 Int32로 승격하고도 262,400 → 131,328 B로 **약 50.0% 감소**했고, 준비 중앙값은 두 배열을 만드는 비트맵의 10.14 µs에서 7.10 µs로 줄었다. [토큰 수·전문가 수·top-k 탐색 CSV](synthetic-regime.csv)

## 전체 모델 프리필과 Nsight Systems

배치 1의 두 WikiText 구간을 각 실행에서 9쌍씩 비교했다. 지연은 기존 혼합 폭 대비 양방향 비트맵의 쌍별 변화율 중앙값이다. 전체 피크 감소량은 두 번 모두 같았고, 최종 위치 FP16 로짓은 모든 비교에서 비트 단위로 일치했다.

| 모델 | 토큰 | 전체 프리필 피크 감소 | 프리필 지연 변화 첫 실행 / 독립 재실행 |
|---|---:|---:|---:|
| Granite | 128 | 3,072 B | −3.59% / −5.11% |
| Granite | 2,048 | 53,248 B | −7.17% / −10.72% |
| OLMoE | 128 | 2,560 B | −3.55% / −11.27% |
| OLMoE | 2,048 | 40,960 B | −2.76% / +3.23% |

두 배열을 만드는 같은 비트맵과 비교한 전체 프리필 지연은 일관된 방향을 보이지 않았다. 따라서 모델 지연 결과에는 안정 정렬을 피한 효과가 포함된다. 소비자에서 배열을 제거한 효과로 가장 직접적으로 관측한 수치는 **상주 라우팅 메타데이터와 준비 추가 피크**다. [Granite 전체](granite-model.csv) · [Granite 재실행](granite-model-rerun.csv) · [OLMoE 전체](olmoe-model.csv) · [OLMoE 재실행](olmoe-model-rerun.csv)

별도 Nsight Systems 캡처에서 Granite 2,048토큰 프리필의 `route_prepare` NVTX 범위를 CUDA API correlation ID로 GPU 커널에 연결했다. 입력 구간별 24레이어의 커널 실행 시간 합은 안정 정렬 약 1,140 µs, 같은 비트맵에서 배열 두 개를 생성하면 약 105 µs, 양방향 비트맵은 약 66 µs였다. 커널 수는 각각 288, 72, 48개다. 이 합계는 GPU 이벤트 처리량과 별개이며, profiler를 켠 wall time을 위 표에 섞지 않았다. [Nsight 집계 CSV](granite-nsight-routes.csv)

## 재현

[고정 리비전의 체크포인트와 WikiText](../README.ko.md#재현)를 준비한 뒤 저장소 루트에서 실행한다. 프로젝트 소스 기준은 `a880131`이며, 이 실험에 추가된 코드를 사용한다. [실험 코드](../../../../experiments/compact_moe_route/bench_bitmap.py) · [인덱스 코드](../../../../experiments/compact_moe_route/bitmap_route.py) · [전체 모델 벤치마크](../../../../experiments/compact_moe_route/bench_bitmap_model.py)

```bash
mkdir -p results/local/triton-route-upstream results/local/nsight-bitmap
revision=dd1bbc52b34d202dfe5ffea1e04fb16166c5c04e
curl -fsSL "https://codeload.github.com/triton-lang/triton/tar.gz/$revision" |
  tar -xz -C results/local/triton-route-upstream --strip-components=3 --wildcards '*/python/triton_kernels/*'
export PYTHONPATH=.:results/local/triton-route-upstream
corpus=results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet
model=results/local/granite-input/model
# OLMoE는 model=results/local/olmoe-input
bench=experiments/compact_moe_route/bench_bitmap.py
full=experiments/compact_moe_route/bench_bitmap_model.py
python "$bench" "$model" "$corpus" results/local/bitmap-upstream.csv --sizes 1 32 128 512 2048 --seed 101 --upstream
python "$bench" "$model" "$corpus" results/local/bitmap-combine.csv --sizes 2048 --seed 113 --upstream --combine-blocks 128 512 1024
python "$full" "$model" "$corpus" results/local/bitmap-model.csv --seed 37
python "$full" "$model" "$corpus" results/local/bitmap-model-rerun.csv --seed 91
python experiments/compact_moe_route/bench_bitmap_regime.py results/local/bitmap-regime.csv
/usr/local/cuda-12.6/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
  --output=results/local/nsight-bitmap/granite \
  python "$full" "$model" "$corpus" results/local/nsight-bitmap/granite.csv --nsight --sizes 2048
```
