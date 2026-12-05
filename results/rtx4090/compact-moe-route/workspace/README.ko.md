# MoE 작업 공간 연구 기록

두 FP16 체크포인트에서 라우팅 배열을 좁혀도 전체 모델 피크가 거의 줄지 않았다. 이번에는 피크를 지배하는 전문가 활성값과 down projection 출력을 대상으로, 토큰별 top-k 합산 순서를 보존하는 경로를 비교했다. 실제 체크포인트와 WikiText 입력은 [기존 레이어 실험](../README.ko.md)과 같다.

## 선행 방법이 줄인 비용

| 연구·구현 | 바꾼 데이터 경로 | 이번 실험과의 관계 |
|---|---|---|
| [MegaBlocks](https://arxiv.org/abs/2211.15841) | 블록 희소 Grouped GEMM으로 전문가별 용량 패딩과 토큰 드롭의 절충을 바꾼다. | 희소 타일 스케줄링의 기준 사례다. |
| [ScatterMoE](https://arxiv.org/html/2403.08245) | ParallelLinear가 gather/scatter와 전문가 행렬곱을 묶는다. 여러 전문가의 출력을 토큰 순서로 배치하고 별도 가중 합산을 수행한다. | 입력 gather를 융합한 기존 프로젝트 경로와 문제의식이 같다. 출력 행을 유지하는 비용이 남는다. |
| [SonicMoE](https://arxiv.org/html/2512.14080v2) | GEMM 입출력과 활성화를 융합해 학습용 저장 활성값을 줄인다. 출력 임시값의 재사용과 atomic 합산의 결정성·정밀도 절충을 논의한다. Token rounding은 전문가 배정 수도 조정한다. | 순서 고정과 atomic을 별도로 실측했다. 커널 M 타일 변경에서는 원래 배정을 그대로 사용했다. |
| [FusedXpert](https://sc25.supercomputing.org/proceedings/posters/poster_files/post173s2-file3.pdf), [MonoMoE](https://arxiv.org/html/2609.04244v1) | FusedXpert는 fine-grained MoE의 출력 스케일 및 합산 비용을 분석한다. MonoMoE는 디코드에서 타일 준비 신호를 사용해 routing·quantization·FC1·FC2·reduce를 persistent kernel 안에서 연결한다. | 이 실험은 CUDA Graph로 그래프 실행 오버헤드를 줄이되, FC1/FC2 코드와 합산 순서를 유지한다. |
| [cuDNN MoE grouped GEMM](https://docs.nvidia.com/cudnn/latest/operations/MoeGroupedMatmul/), [streaming signal contract](https://docs.nvidia.com/cudnn/latest/operations/MoeGroupedMatmul/streaming_signal_contract) | SCATTER/COMBINE과, SM100에서 down projection의 출력 열 묶음이 준비되면 소비자를 깨우는 신호 규약을 공개한다. | 출력 열 단위 생산·소비에 직접 관련된 선례다. 여기서는 RTX 4090에서 열 묶음 사이의 재사용을 스트림 순서로 보장한다. |
| [DeepEP](https://github.com/deepseek-ai/DeepEP), [DeepGEMM Mega MoE](https://github.com/deepseek-ai/DeepGEMM), [NVLinkOneSided](https://arxiv.org/html/2611.13188v1) | dispatch/combine 통신을 최적화하거나 계산과 중첩한다. NVLinkOneSided는 rank-major 버퍼로 전송 및 별도 전문가 복제를 줄이고 GEMM에서 직접 gather한다. | 작업 공간 절감이 통신량을 바꾸는 사례다. 이번 수치는 단일 GPU의 로컬 전문가 연산이다. |
| [vLLM 토큰 분할 논의](https://github.com/vllm-project/vllm/issues/31985), [모듈형 작업 공간](https://github.com/vllm-project/vllm/blob/main/docs/design/fused_moe_modular_kernel.md) | M 축 토큰 분할과 작업 공간을 실제 서빙 커널에서 다룬다. | 토큰을 나누는 것은 비교 기준이다. 여기서는 분할에 따른 준비·계산 비용을 분리했다. |
| [Fast Segmented Sort on GPUs](https://www.ssslab.cn/assets/papers/2017-hou-fastsegsort.pdf), [ModernGPU](https://moderngpu.github.io/segsort.html) | 작은 구간의 정렬을 함께 처리한다. 복합 키를 사용한 전역 정렬과 전용 구간 정렬이 알려져 있다. | 토큰 구간과 전문가 ID를 하나의 키로 만든 실험과, 구간마다 독립적인 CTA를 사용한 실험의 알고리즘 선례다. |

## 실험 순서

1. **비교 기준**은 기존 전체 순서 고정 경로다. 열 분할은 down projection과 합산을 채널 묶음별로 실행해 임시 행을 재사용한다. 토큰 분할은 구간마다 두 GEMM과 합산을 완결한다. atomic 기준은 FP32 출력에 직접 더한다. 모든 방식은 어떤 토큰을 어떤 전문가로 보낼지 정해진 뒤 시작한다.
2. **복합 키로 한 번 정렬**에서는 안정 정렬의 키를 `구간 × 전문가 수 + 전문가 ID`로 놓고, 각 구간의 상대 token ID, inverse 및 끝 오프셋을 같이 만든다. **구간별 블록 정렬**에서는 한 Triton 커널에 구간별 독립 CTA를 두고, 각 CTA가 안정 순열·히스토그램·오프셋을 기록한다. 블록 정렬은 구간당 최대 4,096배정으로 제한했다. 두 방법 모두 마지막의 짧은 구간까지 처리한다.
3. **M 타일 축소**는 작은 토큰 구간에서 전문가당 패딩 연산이 줄어드는지 확인하기 위해 기본 64를 32·16과 비교했다. 열 분할과 토큰 분할을 두 축으로 함께 쓴 조건도 측정했다.
4. **전체 모델 프리필**은 2,048토큰 배치 1에서 모든 전문가 레이어에 동일한 후보를 적용했다. 혼합 폭을 고정하고 마지막 위치의 FP16 로짓을 비트 단위로 비교했다. 모델은 KV 캐시를 생성한다.

레이어 실험은 RTX 4090, PyTorch 2.14.1+cu126, Triton 3.8.0, Transformers 5.20.2로 실행했다. 각 토큰 수에 두 WikiText 구간과 처음·중간·마지막 레이어의 6개 입력이 있다. GPU 지연은 순서를 섞어 16회 CUDA Graph 재실행을 7묶음 측정한 중앙값이다. 추가 피크는 그래프 밖 단일 호출에서 호출 직전보다 증가한 PyTorch 할당량이다. 전체 모델 지연은 순서를 섞은 7회 반복의 동기화 wall time을 기준으로 하고, 피크는 allocator 캐시를 비운 별도 반복에서 모델 가중치를 포함해 기록했다. GPU는 다른 작업과 공유했다.

## 결과와 다음 설계에 반영한 점

### 1. 출력 열 분할이 토큰 분할보다 완만한 절충점을 제공했다

| 실제 2,048토큰 레이어 | 전체 순서 고정 추가 피크 | 256열 분할 추가 피크 | 512토큰 블록 정렬 + 순서 고정 추가 피크 |
|---|---:|---:|---:|
| Granite | 48.06 MiB | 28.06 MiB | 16.06 MiB |
| OLMoE | 96.06 MiB | 48.06 MiB | 32.06 MiB |

모든 열 분할과 토큰 분할 조건에서 기록한 FP16 출력은 두 모델의 Int32 기준과 비트 단위로 일치했다. Atomic 기준은 2,048토큰에서 Granite 24.09 MiB, OLMoE 48.09 MiB였고, 모델당 6개 사례 모두에서 Int32 기준과 비트 차이가 관측됐다. 512토큰 블록 정렬과 함께 M 타일을 64에서 32로 줄이자 Granite에서는 기준 대비 쌍별 지연 증가가 +127.04%에서 +96.12%로 줄었다. OLMoE에서는 +216.56%에서 +222.64%로 바뀌었다. 타일 축소의 이득은 두 모델에서 일관되지 않았다. [1차 비교](granite-screen.csv) · [Granite 타일 비교](granite-tiles.csv) · [OLMoE 타일 비교](olmoe-tiles.csv)

### 2. 토큰 구간의 정렬을 개선해도 계산 비용이 남았다

각 셀은 **구간별 준비 호출 / 복합 키 전역 정렬 / 구간별 블록 정렬**의 중앙값이다. 전문가 연산은 제외했다.

| 2,048토큰의 구간 크기 | Granite 준비 (µs) | OLMoE 준비 (µs) |
|---:|---:|---:|
| 128 | 417.34 / 33.41 / 3.99 | 426.62 / 34.02 / 4.03 |
| 256 | 223.51 / 32.64 / 8.96 | 228.40 / 34.24 / 9.09 |
| 512 | 133.31 / 32.85 / 26.78 | 136.26 / 33.41 / 27.01 |

512토큰 구간에서 세 방식의 준비 피크는 Granite에서 148,992 / 670,720 / 66,048 B, OLMoE에서 148,992 / 671,232 / 66,560 B였다. 두 구현 모두 구간별 기준과 라우팅 배열 값이 일치했다. 별도의 경계 비교는 홀수 전문가 수, 마지막 부분 구간과 두 인덱스 폭을 포함했다. [Granite 준비 CSV](granite-prepare.csv) · [OLMoE 준비 CSV](olmoe-prepare.csv)

512토큰 블록 정렬을 적용한 전체 전문가 경로의 지연 중앙값은 Granite 980.48 µs, OLMoE 6,334.56 µs였다. 분할 없는 기준은 각각 431.04 µs와 1,996.54 µs였다. OLMoE에서 512토큰씩 네 구간으로 나누면 M=64 타일 수 중앙값은 288개에서 391.5개로 늘고, 활성 전문가 수를 구간별로 더하면 64개에서 252.5개로 늘었다. 이 두 수치는 패딩과 전문가 가중치 재방문 가능성을 설명한다. 실제 DRAM 전송량은 측정하지 않았다. [Granite 전체 경로](granite-local.csv) · [OLMoE 전체 경로](olmoe-local.csv) · [Int32/혼합 폭 비교](granite-windows.csv)

### 3. 작업 공간 제한을 텐서의 생존 구간으로 계산했다

토큰 수를 (T), 배정 수를 (A=T k), 은닉 폭을 (H), 전문가 중간 폭을 (F), 열 묶음 폭을 (C), 라우팅 배열의 할당 크기를 (R)이라 두면, 측정한 FP16 전체 순서 고정 경로의 최대 동시 할당은 (2A(F+H)+R)이다. 열 분할 경로는 활성값, 열 묶음 scratch, 최종 출력을 동시에 보유하므로 (2A(F+C)+2TH+R)이다. 2,048토큰의 128·256·512열 양쪽 모델에서 이 식의 예측과 관측값이 일치했다. 여기서 (R)에는 측정한 allocator 오프셋 블록의 512 B 단위를 사용했다. 다른 크기 또는 allocator에서는 정렬 작업 공간이 별도 피크를 만들 수 있다.

전체 순서 고정 피크의 60%를 제한으로 두고, 측정한 열 폭 후보 중 제한을 만족하는 것만 남겼다. development 구간에서 지연 중앙값이 가장 낮은 후보를 고르면 두 모델 모두 256열이었다. 선택에 사용하지 않은 validation 구간의 순서 고정 대비 쌍별 지연 중앙값은 Granite −1.99%, OLMoE −6.46%였다. 이 평가는 두 체크포인트와 제한된 열 폭 후보의 실험이며, 다음 전체 모델 독립 재실행에서 일반적인 속도 향상을 확인하지는 못했다.

### 4. 전체 모델에서 절약량은 재현됐고 지연은 달라졌다

지연 열은 Int32 변경 없이 같은 혼합 폭끼리 비교한 쌍별 중앙값이며, 음수는 낮은 지연이다. 두 전구간 실행에서 피크와 마지막 로짓 일치를 재현했다.

| 모델 | 방법 | 전체 프리필 피크 | 기준 대비 감소 | 지연 변화 첫 실행 / 재실행 |
|---|---|---:|---:|---:|
| Granite | 전체 순서 고정 | 2,846,631,424 B | 0 MiB | 0 / 0 |
| Granite | 128열 분할 | 2,821,465,600 B | 24 MiB | +2.24% / +22.47% |
| Granite | 256열 분할 | 2,825,659,904 B | 20 MiB | −8.32% / +6.85% |
| Granite | 512열 분할 | 2,834,048,512 B | 12 MiB | −9.12% / +1.28% |
| Granite | 512토큰 블록 정렬 | 2,813,076,992 B | 32 MiB | +45.96% / — |
| OLMoE | 전체 순서 고정 | 14,251,103,744 B | 0 MiB | 0 / 0 |
| OLMoE | 128열 분할 | 14,196,577,792 B | 52 MiB | +3.13% / +3.48% |
| OLMoE | 256열 분할 | 14,200,772,096 B | 48 MiB | −0.20% / −0.49% |
| OLMoE | 512열 분할 | 14,209,160,704 B | 40 MiB | −1.94% / +0.73% |
| OLMoE | 512토큰 블록 정렬 | 14,183,995,392 B | 64 MiB | +130.83% / — |

[Granite 전체 프리필](granite-model.csv) · [Granite 재실행](granite-model-rerun.csv) · [OLMoE 전체 프리필](olmoe-model.csv) · [OLMoE 재실행](olmoe-model-rerun.csv)

### 5. 다른 축의 분할과 원자 연산 없는 FC2 writeback

Astra Ultra 검토에서 제안한 방식은 토큰 구간 대신 원래 top-k 슬롯을 한 번에 하나씩 순회한다. 슬롯별 전문가 정렬은 복합 키 한 번으로 준비한다. 한 슬롯에는 토큰마다 배정이 하나씩만 있으므로, FC2 타일의 각 출력 위치에 쓰는 주체도 하나다. FC2 결과를 FP16으로 반올림한 뒤 원본과 같은 FP32 FMA로 누산하며, 마지막 슬롯은 최종 FP16 출력을 기록한다. 슬롯 사이의 스트림 순서가 원래 합산 순서를 보장한다. 이 epilogue는 top-k 슬롯 전체의 FP16 전문가 행 버퍼를 생성하지 않는다. cuDNN의 FROST COMBINE에서도 FC2와 가중 scatter-add를 융합한다. 이번 실험의 비교 대상은 RTX 4090에서 슬롯 순서와 단일 쓰기 주체로 구성한 경로다. [cuDNN FROST COMBINE](https://docs.nvidia.com/cudnn/operations/MoeGroupedMatmul/#frost-combine-support)

2,048토큰, top-8에서 두 방식은 GEMM 호출당 2,048개 배정을 처리한다. 구간 방식은 256토큰의 여덟 슬롯을 함께, 슬롯 방식은 2,048토큰의 한 슬롯을 함께 실행한다.

| 모델 | 방법 | 레이어 추가 피크 | 레이어 GPU 지연 중앙값 | 전체 모델 추가 비교의 피크 | 전체 모델 지연 중앙값 |
|---|---|---:|---:|---:|---:|
| Granite | 전체 순서 고정 | 48.06 MiB | 433.98 µs | 2,846,631,424 B | 22.24 ms |
| Granite | 256토큰 블록 정렬 | 10.06 MiB | 1,665.88 µs | 2,808,407,040 B | 50.71 ms |
| Granite | 슬롯 순서 FP32 누산 | 14.22 MiB | 1,673.70 µs | 2,811,144,192 B | 54.36 ms |
| OLMoE | 전체 순서 고정 | 96.06 MiB | 2,143.43 µs | 14,251,103,744 B | 50.57 ms |
| OLMoE | 256토큰 블록 정렬 | 20.06 MiB | 12,185.70 µs | 14,183,502,848 B | 216.06 ms |
| OLMoE | 슬롯 순서 FP32 누산 | 28.22 MiB | 12,312.96 µs | 14,183,502,848 B | 219.75 ms |

슬롯 순서 합산의 FP16 출력은 레이어와 전체 프리필 모두 비트 단위로 일치했다. 같은 수의 배정을 한 번에 실행하는 토큰 구간 방식과 비교하면, 슬롯 방식은 별도의 전문가 행을 없앴지만 프롬프트 전체의 FP32 carry를 유지했다. 실측 레이어 피크는 오히려 높았고 지연도 개선되지 않았다. [Granite 레이어](granite-slots.csv) · [Granite 모델](granite-slots-model.csv) · [OLMoE 레이어](olmoe-slots.csv) · [OLMoE 모델](olmoe-slots-model.csv)

가중치 재방문의 영향을 구분하기 위해 FC1·SwiGLU를 전체 배정에 대해 한 번 실행하고, FC2만 슬롯별로 수행하는 변형도 구현했다. 슬롯별 gather는 전체 라우팅의 역위치로 FC1 출력 행을 찾아 읽는다. 이 변형과 슬롯마다 FC1을 실행하는 경로를 같은 실행에서 비교했다.

| 모델 | 슬롯별 FC1·FC2 지연 | 전체 FC1 한 번 + 슬롯별 FC2 지연 | 변형의 추가 피크 | 256열 분할 지연 / 추가 피크 |
|---|---:|---:|---:|---:|
| Granite | 1,808.22 µs | 622.64 µs | 29,664,256 B | 454.05 µs / 29,426,176 B |
| OLMoE | 12,335.33 µs | 4,437.95 µs | 59,025,408 B | 2,198.84 µs / 50,397,696 B |

FC1을 공유해 두 모델의 슬롯 지연이 줄었고 출력은 12개 사례에서 모두 비트 단위로 일치했다. 256열 분할과 비교하면 두 모델에서 피크와 지연 모두 더 높았다. 전체 모델 재측정은 슬롯별 FC1·FC2 원형까지만 했다. [Granite FC1 공유 실험](granite-shared-up.csv) · [OLMoE FC1 공유 실험](olmoe-shared-up.csv) · [슬롯 epilogue](../../../../experiments/compact_moe_route/workspace_slots.py)

## 재현

[입력 준비](../README.ko.md#재현) 후 저장소 루트에서 아래 명령을 실행한다. `name`과 `model`을 바꾸면 두 체크포인트에 같은 절차를 적용할 수 있다. 소스 기준 커밋은 `a880131`이다. [레이어 벤치마크](../../../../experiments/compact_moe_route/bench_workspace.py) · [전체 모델 벤치마크](../../../../experiments/compact_moe_route/bench_workspace_model.py) · [구간 라우팅 커널](../../../../experiments/compact_moe_route/workspace_routes.py)

```bash
export PYTHONPATH=.
name=granite
model=results/local/granite-input/model
# OLMoE는 name=olmoe model=results/local/olmoe-input
corpus=results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet
out=results/local/workspace
mkdir -p "$out"
bench=experiments/compact_moe_route/bench_workspace.py
full=experiments/compact_moe_route/bench_workspace_model.py

python "$bench" "$model" "$corpus" "$out/$name-tiles.csv" --sizes 2048 --seed 29 \
  --methods ordered atomic columns-128 columns-256 columns-512 columns-1024 tokens-512 windows-512 \
    windows-512+blockm-32 windows-512+blockm-16 windows-1024 windows-1024+blockm-32 \
    columns-256+windows-512 columns-256+windows-512+blockm-32 blockm-32
python "$bench" "$model" "$corpus" "$out/$name-local.csv" --sizes 2048 --seed 53 \
  --methods ordered columns-256 tokens-128 windows-128 local-128 tokens-256 windows-256 local-256 \
    tokens-512 windows-512 local-512 local-512+blockm-32
python "$bench" "$model" "$corpus" "$out/$name-prepare.csv" --sizes 2048 --seed 67 --route-only 128 256 512
python "$full" "$model" "$corpus" "$out/$name-model.csv" \
  --methods columns-128 columns-256 columns-512 local-512
python "$full" "$model" "$corpus" "$out/$name-model-rerun.csv" --seed 67 \
  --methods columns-128 columns-256 columns-512
```

초기 Granite 탐색과 레이아웃 비교를 재현하는 명령은 다음과 같다.

```bash
python "$bench" results/local/granite-input/model "$corpus" "$out/granite-screen.csv" \
  --methods ordered atomic columns-128 columns-256 columns-512 tokens-256 tokens-512 tokens-1024 \
    tokens-768 columns-256+tokens-512
python "$bench" results/local/granite-input/model "$corpus" "$out/granite-windows.csv" \
  --sizes 2048 --layouts int32 mixed --methods ordered columns-256 columns-512 tokens-256 windows-256 \
    tokens-512 windows-512 tokens-768 windows-768 tokens-1024 windows-1024
```

슬롯 순서 실험은 다음 명령으로 재현한다. 초기 Granite 레이어 탐색은 `--sizes 512 2048`로 두 크기를 함께 측정했다.

```bash
python "$bench" "$model" "$corpus" "$out/$name-slots.csv" --sizes 2048 --seed 83 \
  --methods ordered columns-256 local-256 slots slots-m32
python "$full" "$model" "$corpus" "$out/$name-slots-model.csv" --seed 83 \
  --methods columns-256 local-256 slots
python "$bench" "$model" "$corpus" "$out/$name-shared-up.csv" --sizes 2048 --seed 109 \
  --methods ordered columns-256 slots slots-shared-up
```
