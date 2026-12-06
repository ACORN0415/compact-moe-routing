# Granite MoE 라우팅 인덱스 압축

MoE의 토큰별 top-k 라우팅은 토큰 방향으로 길이가 고정된 목록이고, 전문가 방향으로 전치하면 길이가 제각각인 목록이다. 이 실험은 두 번째 목록을 Grouped GEMM에서 직접 읽고, 첫 번째 목록 순서대로 전문가 출력을 합산하는 동안 필요한 인덱스의 저장량을 줄인다.

## 기존 형식과 데이터 패턴

| 형식 | 잘 맞는 패턴과 비용 |
|---|---|
| COO | 행과 열을 배정마다 기록한다. 순서가 없는 배정을 만들기 쉽고, 전문가별 연속 접근을 위해서는 그룹화와 토큰 순서 복구가 필요하다. |
| CSR / CSC | 가변 길이 행 또는 열에 오프셋을 둔다. 전문가를 행으로 보면 expert-major CSR이며, 토큰×전문가 행렬의 관점에서는 CSC다. |
| ELL / HYB / SELL-C-σ | ELL은 길이가 균일한 목록에 적합하다. HYB는 넘치는 항목을 별도 COO에 저장하고, SELL은 행을 묶어 패딩 범위를 줄인다. 토큰별 고정 top-k는 길이 패딩이 없지만, 전문가별 ELL은 가장 바쁜 전문가에 맞춰 패딩한다. [SELL-C-σ](https://arxiv.org/abs/1307.6209) |
| CSR5 | 불규칙한 CSR 항목을 타일로 나누어 SpMV 병렬 작업의 균형을 개선한다. 반복 연산에 쓸 타일 메타데이터와 변환이 추가된다. [CSR5](https://arxiv.org/abs/1503.05032) |
| BSR / Blocked-ELL | 비어 있지 않은 블록마다 인덱스 하나로 밀집 계산을 실행한다. MoE 학습의 MegaBlocks와 서빙에서 KV 페이지를 참조하는 FlashInfer가 블록 구조를 활용한다. 블록 내부가 비어 있으면 패딩이나 추가 마스크가 필요하다. [MegaBlocks](https://arxiv.org/abs/2211.15841) · [FlashInfer](https://arxiv.org/abs/2501.01005) · [Blocked-ELL](https://developer.nvidia.com/blog/accelerating-matrix-multiplication-with-block-sparse-format-and-nvidia-tensor-cores/) |
| 고정 top-k 위치 목록 | DeepSeek Sparse Attention처럼 쿼리마다 선택한 KV 토큰 위치를 기록한다. 물리적 KV 페이지 배치와 각 쿼리의 논리적 선택은 각각의 인덱싱 문제다. [DeepSeek-V3.2 기술 보고서](https://modelscope.cn/models/deepseek-ai/DeepSeek-V3.2/resolve/master/assets/paper.pdf#page=3) · [PagedAttention](https://arxiv.org/abs/2309.06180) |
| 비트맵 / 2:4 | 마스크 범위가 제한적이면 비트맵으로 존재 여부를 압축할 수 있다. 2:4는 4개마다 2개의 유효값을 갖는 가중치 패턴에 특화된 별도 형식이다. [cuSPARSELt](https://docs.nvidia.com/cuda/cusparselt/) |

Granite 3.0 1B A400M Instruct의 24개 레이어는 토큰당 8개 전문가를 32개 중에서 고른다. WikiText 테스트의 떨어진 두 구간에서 32·128·512·2,048토큰 프리필과 128토큰 프롬프트 뒤 4회의 단일 토큰 캐시 디코드에 대해 라우터 ID와 가중치를 수집했다. 각 구간에서 프리필 길이들은 같은 시작점을 사용한다. GPU 벤치마크는 두 구간에서 처음·중간·마지막 레이어의 각 프리필과 첫 디코드만 사용한다. 라우팅은 실제 모델에서 수집했고, 벤치마크의 은닉 입력과 FP16 전문가 가중치는 Granite의 실제 크기인 H=1,024, F=512로 생성한 합성 데이터다. 단일 토큰도 동일한 Grouped GEMM 경로로 비교하며, 별도의 모델 디코드 GEMV 속도는 측정하지 않는다.

## 형식과 구현

전문가 종료 오프셋은 Int32, 전문가 순서의 토큰 ID와 토큰 순서의 역위치 배열은 독립적으로 폭을 선택한다. 배정 수를 A, 전문가 수를 E라고 하면 두 배열이 필요한 순서 고정 병합 경로의 논리적 크기는 **4E + A × (토큰 ID 바이트 + 역위치 바이트)**다. 이 수치는 allocator 피크와 정렬의 임시 공간을 포함하지 않는다. 전문가별 배정 순서를 유지하며, 경쟁하는 형식 사이에서 같은 입력과 같은 타일을 사용한다.

1. **16비트 후보**는 각 배열의 범위가 65,536칸 이하일 때 UInt16을 쓴다.
2. **8비트 허용 후보**는 256칸 이하인 배열을 UInt8까지 줄인다. 일부 FP16 비교에서 8비트 토큰 ID를 읽는 첫 번째 SwiGLU 행렬곱이 기준과 작게 달랐다. 별도로 같은 입력 버퍼를 병합한 진단에서는 UInt8 역위치 병합 결과가 일치했다.
3. **혼합 폭 후보**는 토큰 ID를 UInt16 이상으로 두고 역위치만 UInt8까지 허용한다. 기존 정렬 결과를 사용하고, 융합 메타데이터 커널이 선택한 폭으로 바로 기록한다. 크기 판단은 텐서 모양만 사용한다. 65,536칸을 넘으면 해당 배열만 Int32로 돌아간다.

`prepare_route(..., index_layout="mixed")`로 준비한 경로를 기존 `moe_forward(..., route=route)`에 전달할 수 있다. 기본 경로는 Int32다. `keep_assignments=True`인 경우 원자적 합산에 필요한 정방향 배정 위치도 같은 폭 규칙으로 저장할 수 있다.

모든 24개 레이어에서 전문가별 고정 길이 ELL 슬롯 수를 실제 배정 수로 나눈 값의 중앙값은 프리필 조건별 **2.53~2.81배**였다. 단일 토큰 디코드는 항상 32개 전문가 중 8개만 활성화되어 **4배**였다. 이 비율은 ELL의 패딩 구조 비교이며 GPU 지연 실측을 뜻하지 않는다.

| Granite 입력 | Int32 인덱스 | UInt16 후보 | UInt8 허용 후보 | 혼합 폭 |
|---|---:|---:|---:|---:|
| 단일 토큰 | 192 B | 160 B | 144 B | 152 B |
| 32토큰 | 2,176 B | 1,152 B | 640 B | 896 B |
| 128토큰 | 8,320 B | 4,224 B | 3,200 B | 4,224 B |
| 512토큰 | 32,896 B | 16,512 B | 16,512 B | 16,512 B |
| 2,048토큰 | 131,200 B | 65,664 B | 65,664 B | 65,664 B |

## RTX 3080 결과

- 16비트 후보는 변경된 입력을 사용한 90개 비교에서 FP16 기준과 요소별로 일치했다.
- 8비트 허용 후보는 단일 토큰에서 라우팅 준비부터 전문가 출력까지의 쌍별 지연 변화 중앙값이 두 구간에서 각각 **+7.5%, +9.0%**였고, 해당 18개 비교가 모두 느렸다. 전체 후보 비교 중 FP16 결과의 최대 절대 차이는 **0.0009765625**, 최대 상대 L2 차이는 **약 0.0113%**였다.
- 혼합 폭 후보는 변경된 입력을 사용한 90개 비교에서 Int32 라우팅 배열 및 FP16 전문가 출력과 요소별로 일치했다. 입력 길이·코퍼스 구간별 쌍별 전체 지연 변화의 중앙값은 **−1.0%~+0.9%**였고, 개별 비교의 산포는 더 컸다. 현재 근거는 라우팅 배열 저장량 절감이다.
- 크기 경계 검증은 0개, 256/257개, 65,536/65,537개 배열과 소형 정렬·융합 준비·분리 준비를 포함한다. UInt16을 읽는 gather와 병합은 32,768 및 65,535 인덱스도 확인한다.

[원본 CSV, 환경, 결과 요약](../../results/rtx3080/compact-moe-route/)

한 체크포인트와 RTX 3080에서 수행한 비교다. 속도는 라우터 로짓 계산 이후의 전문가 단계에서만 측정했다. 전체 모델 품질·처리량, 타 GPU, 다른 MoE 아키텍처에 대해서는 성능을 수치화하지 않았다. 어텐션 KV 인덱스와 정적 가중치 형식은 위 문헌 조사에 포함된다.

## RTX 4090의 전체 모델과 서빙

Granite와 OLMoE의 실제 체크포인트로 범위를 넓혔다. 같은 커널·입력에서 Int32와 혼합 폭을 비교한 결과는 전체 모델 프리필과 디코드에 적용한 할당 피크와 처리량을 기록한다. [전체 모델의 인덱스 폭 대조](../../results/rtx4090/compact-moe-route/model/README.ko.md)

동시 서빙 실험에서는 미래 레이어의 KV와 FC1이 읽기를 마친 정규화 입력을 전문가 작업 공간으로 사용한다. 레이어마다 그 공간과 외부 한도로 가능한 토큰 묶음과 FC2 패널을 선택한다. 같은 묶음에서 저장 위치만 바꾼 대조와, 같은 메모리 상한에서 외부 경로도 튜닝한 대조에 대해 로짓·토큰·KV 일치와 단계별 Nsight 시간을 기록했다. [서빙 결과·원본·재현](../../results/rtx4090/compact-moe-route/output-reuse/serving/README.ko.md)

## 재현

Granite 모델과 WikiText는 [체크포인트 준비 모듈](../../src/granite_prepare.py)에 지정한 공개 리비전을 사용한다. 저장소 루트에서 실행한다.

```bash
export PYTHONPATH=.
mkdir -p results/local
python experiments/compact_moe_route/capture.py MODEL_DIR WIKITEXT_PARQUET results/local/granite-route.pt
for seed in 1 2 3; do
  python experiments/compact_moe_route/bench.py results/local/granite-route.pt \
    "results/local/compact-route-$seed.csv" --seed "$seed" --check-boundaries
  python experiments/compact_moe_route/bench.py results/local/granite-route.pt \
    "results/local/mixed-route-$seed.csv" --seed "$seed" --layouts mixed --check-boundaries
done
python experiments/compact_moe_route/summarize.py results/local/granite-route.pt \
  results/local/compact-route-{1,2,3}.csv
python experiments/compact_moe_route/summarize.py results/local/granite-route.pt \
  results/local/mixed-route-{1,2,3}.csv
```

CUDA Graph의 세 구간을 따로 측정한다. 라우팅 준비만, 준비된 라우팅으로 전문가 연산만, 그리고 라우팅 준비부터 전문가 출력까지다. CUDA 이벤트로 40회 재실행을 한 묶음으로 측정하고, 실행 순서를 바꾼 11묶음의 중앙값을 각 프로세스에서 기록한다. 라우팅 ID와 활성값을 바꾼 뒤 캡처한 그래프를 재실행해 검증한다. 지연 비교는 동일 레이어·입력·시드의 Int32 기준과 쌍을 이룬다.

[같은 Granite 라우팅에서 vLLM 공개 커널과 비교](../../results/rtx3080/compact-moe-route/vllm/README.ko.md)
