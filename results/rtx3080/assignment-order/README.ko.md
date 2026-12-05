# 배정 순서 출력과 커널 내부 그룹화

RTX 3080의 Granite 3.0 1B A400M Instruct 실제 FP16 활성값·전문가 가중치·top-k 결과를 사용했다. 준비 범위의 앞에는 이미 계산된 top-k가 있고, 끝에는 순서 고정 FP32 합산 후 FP16 토큰 출력이 있다. PyTorch 2.14.0+cu132, Triton 3.8.0 및 Transformers 5.22.2를 사용했다. CUDA Graph 재실행과 그래프 밖 추가 피크 PyTorch 할당량을 비교했다. 본 실험은 한 레이어의 전문가 경로를 대상으로 한다.

## 반복한 후보

| 경로 | 저장과 실행 |
|---|---|
| 기존 혼합 폭 | 전문가 오프셋, 입력 토큰 ID, 출력 역위치로 Grouped GEMM을 호출한다. 실험에서 전체 버퍼와 256열 분할을 각각 기준으로 두었다. |
| 배정 순열 하나 | 전문가 오프셋과 정렬된 원래 배정 번호만 보관한다. FC1은 배정 번호를 top-k로 나눠 입력 토큰을 읽고, FC2는 동일한 번호를 출력 행의 주소로 사용한다. 각 배정이 다른 행에 기록되므로 원자적 덧셈 없이 기존 top-k 순서로 합산한다. |
| 출력 타일 및 패널 | 물리적 출력 순서를 `[토큰, 특징 타일, top-k 슬롯, 타일 내 특징]`으로 바꾼 후보와, FC2의 256열 패널을 재사용하는 후보를 비교했다. |
| 비트맵 준비 | 배정 32개 이하에서 전문가별 비트맵의 popcount로 안정 순번을 계산해 배정 순열을 직접 작성한다. |
| 슬롯 직접 실행 | 각 배정이 원래 top-k ID에서 전문가를 읽고 양쪽 투영의 행과 출력 슬롯을 직접 결정한다. 준비용 배열이 없다. |
| 커널 안에서 그룹화 | 각 투영 CTA가 top-k ID에서 해당 전문가에 속한 배정을 찾아, 배정 순서대로 Tensor Core 타일에 모은다. 한 변형은 배정 순번으로 CTA를 띄우고 각 전문가의 타일 첫 슬롯만 실행한다. 다른 변형은 전문가마다 CTA를 띄우고 같은 전문가의 나머지 타일을 순회한다. 양쪽 모두 행을 바로 원래 배정 슬롯에 쓰며 전역 라우팅 배열이 없다. |

출력을 원래 토큰 슬롯에 직접 쓰는 기법은 [ScatterMoE](https://openreview.net/pdf?id=YDZ7GeFLxq)와 [cuDNN SCATTER](https://docs.nvidia.com/cudnn/operations/MoeGroupedMatmul/)에서 이미 사용된다. 정렬 없는 배정 단위 연산도 [공개 FP8 구현](https://huggingface.co/kernels-community/finegrained-fp8/commit/1a264fc)에서 확인된다. [MonoMoE](https://arxiv.org/abs/2609.04244)는 디코드 단계에서 온칩 라우팅 메타데이터로 전문가별 토큰을 선택한다. 이 실험의 질문은 동일한 GEMM 산술과 합산 순서로 **전역 순열을 저장하는 경로**, **배정별 직접 경로**, **두 투영에서 그룹을 재구성하는 경로**의 교차점을 찾을 수 있는가이다.

## 배정 순열과 출력 작업 공간

첫 실험은 WikiText의 0·3072 토큰 오프셋, 다음 실험은 6144·9216 오프셋이었다. 각 구간에서 처음·중간·마지막 레이어를 캡처했다. 별도 입력의 CUDA Graph 재실행에서 라우팅 맵이 기대한 값이며 모든 비교 경로의 FP16 출력이 기존 혼합 폭과 비트 단위로 일치하는지 확인했다. 각 경로를 40회씩 11묶음으로 반복했고, 묶음마다 실행 순서를 섞었다. 홀드아웃의 토큰 수·경로별 18쌍은 6개 입력·레이어 조합을 한 프로세스에서 세 번 타이밍한 값이다.

2,048토큰에서 배정 순열 하나가 차지하는 메타데이터는 **65,664 → 32,896 B**였다. 같은 전체 폭에서 추가 피크는 **50,397,696 → 50,364,928 B**이고 쌍별 지연 중앙값 변화는 **+0.09%**였다. 256열 패널까지 쓰면 기존 전체 폭 대비 추가 피크가 **50,397,696 → 29,393,408 B (41.7% 감소)**였다. 같은 256열로 분할한 기존 경로는 **29,426,176 B**를 사용했다. 작업 공간 절감의 대부분은 공통으로 적용할 수 있는 열 분할에서 나왔다. 같은 패널 폭과 비교한 새 경로의 지연 변화 중앙값은 **−0.44%**였다. 특징 타일 재배치로 일관된 지연 개선은 확인되지 않았다.

[탐색 CSV](assignment-pilot.csv) · [홀드아웃 CSV](assignment-heldout.csv) · [홀드아웃 요약](heldout-summary.txt)


## 순서 고정 다중 토큰 FC2

vLLM의 [정렬 생략 경로](https://docs.vllm.ai/en/v0.34.0/api/vllm/model_executor/layers/fused_moe/fused_moe/)는 작은 배치에서 top-k를 직접 사용한다. [Flint](https://docs.vllm.ai/en/v0.34.0/api/vllm/models/flint/ops/moe/)의 down GEMV도 토큰별 top-k 순서대로 FP32에 합산하여 전체 배정 출력을 저장하지 않는다. 이를 참조해 같은 FP16 Tensor Core 산술로 토큰별 융합 경로를 먼저 구현했다.

후속 후보에서 CTA 하나가 여러 토큰과 출력 열 타일을 맡는다. 토큰마다 아직 합산하지 않은 첫 슬롯을 가리키는 위치를 유지한다. 현재 첫 슬롯에 가장 자주 등장한 전문가를 고르고, 같은 전문가를 기다리는 토큰들을 같은 Tensor Core 행렬곱에서 처리한다. 동점이면 전문가 ID가 작은 쪽을 고른다. 각 행렬곱의 결과는 원래 경로와 같이 FP16으로 반올림한 뒤, 해당 토큰의 FP32 결과에 더한다. 다른 토큰의 진행 순서는 서로 달라도 각 토큰의 슬롯 순서는 유지된다. 최종 출력만 쓰므로 `[토큰, top-k, 은닉 차원]` 형태의 FC2 버퍼가 필요 없다.

현재 위치 중 다수인 항목을 고르는 규칙은 알려진 [Majority Merge](https://doi.org/10.1186/1471-2105-7-S4-S12)다. 적용한 방법은 이 규칙으로 **각 토큰의 top-k 순서를 지키면서 FC2에서 전문가 가중치 타일을 공유**한다. 특징 타일마다 순서를 재구성하는 방식과, 토큰 묶음당 한 번 만든 계획을 여러 특징 타일에서 읽는 방식을 측정한다. 계획의 각 단계는 전문가 ID 8비트와 해당 토큰의 비트마스크 8비트로 저장한다. 비교군은 같은 계획 형식에서 모든 토큰의 같은 슬롯 번호를 먼저 끝내는 방식이다. 전문가 방문 수는 요청한 가중치 타일의 논리적 횟수이며 실제 DRAM 트래픽과는 범위가 다르다.


## 캐시 디코드 비교

`slot-crossover`의 1토큰은 캐시 디코드이고, 2~32토큰은 단일 프롬프트 프리필이다. `slot-decode`와 `cursor-decode`에서는 입력 크기마다 독립된 128토큰 프롬프트를 해당 개수만큼 배치한 뒤, 각 프롬프트의 첫 greedy 토큰을 KV 캐시로 처리했다. 두 측정 모두 실제 Granite 전문가 입력과 가중치를 사용했다.

`slot-decode`에서 vLLM 0.34.0의 기본 FP16 `fused_experts` 경로와 비교했다. 1토큰에서 배정별 직접 실행은 혼합 폭 경로의 130.46 µs에서 88.76 µs로 줄었고, vLLM은 57.75 µs였다. 출력 버퍼를 생략한 16열 융합 FC2는 1토큰에서 125.50 µs였으며, 추가 피크는 혼합 폭의 26,112 B에서 10,240 B로 줄었다. 토큰 수가 늘어나면 슬롯마다 전문가 가중치를 다시 읽는 융합 경로의 지연이 크게 증가했다. 비트맵을 사용하는 투영 내부 그룹화는 2토큰에서 기존 경로보다 쌍별 중앙값 27.03% 빨랐고, 4토큰에서는 4.06% 느렸다. 이 비교에서 vLLM은 토큰 수별 18개 비교 모두에서 프로젝트 혼합 폭보다 빨랐다.

[프리필/디코드 교차점](slot-crossover-summary.txt) · [실제 배치 디코드 CSV](slot-decode.csv) · [배치 디코드 요약](slot-decode-summary.txt)

## 커서 계획 결과

별도 WikiText 구간의 실제 배치 디코드에서 2·4·8·16토큰, 3개 레이어, 2개 구간, 2회 반복을 측정했다. 모델 내부에서 캡처한 실제 활성값과 가중치 및 변경 입력으로 재실행한 그래프를 사용했다. 프로젝트 변형은 총 48개 입력·레이어·반복 비교에서 혼합 폭 FP16 결과와 비트 단위로 일치했다. 합성 검증은 FP16·BF16, 중복 전문가 ID, 한 전문가에 여러 GEMM 타일이 배정되는 경우와 홀수 차원을 포함한다.

| 16토큰 경로 | 전체 CUDA Graph 중앙값 | 추가 피크 | 배치당 논리적 전문가 방문 |
|---|---:|---:|---:|
| vLLM FP16 기본값 | 156.86 µs | 429,568 B | 미계수 |
| 기존 혼합 폭 | 230.99 µs | 394,752 B | 미계수 |
| 토큰별 융합 FC2 | 394.88 µs | 163,840 B | 128 |
| 4토큰, 각 특징 타일에서 순서 재계산 | 443.81 µs | 163,840 B | 114.00 |
| 4토큰, 같은 슬롯 번호끼리 묶는 계획 | 407.40 µs | 164,864 B | 118.17 |
| 4토큰, 다음 전문가가 같은 행을 묶는 계획 | 400.01 µs | 164,864 B | 114.00 |
| 8토큰, 다음 전문가가 같은 행을 묶는 계획 | 452.88 µs | 164,864 B | 98.50 |

표의 지연은 경로별 중앙값이다. 4토큰 계획끼리 쌍별로 비교하면 다음 전문가가 같은 행을 묶는 계획이 **중앙값 2.46% 빠르고 12쌍 모두 이겼다**. 동일한 스케줄을 각 특징 타일에서 다시 계산하는 경로와 비교하면 계획 재사용이 **9.69%** 빨랐다. 4토큰 계획은 토큰별 융합 FC2 기준보다 쌍별 중앙값 **1.72%** 느렸다. 8토큰 계획은 전문가 방문을 가장 많이 줄였으나, 이 조건에서 전체 지연은 4토큰 계획보다 높았다. 추가 피크가 기존 혼합 폭보다 약 **58.2%** 작은 효과는 FC2의 슬롯 출력 버퍼를 없앤 데서 나오며, 토큰별 융합도 같은 효과를 낸다. CUDA Graph 재실행에서의 비교이며, GPU의 실제 DRAM 트래픽이나 모델 전체 처리량을 측정하지 않았다.

[커서 디코드 CSV](cursor-decode.csv) · [요약](cursor-decode-summary.txt) · [환경과 체크포인트 해시](cursor-decode.json)

## 재현

로컬 체크포인트와 WikiText 테스트 파일을 준비한 뒤 저장소 루트에서 실행한다. `--windows`는 토큰화한 코퍼스의 시작 위치다. 배치 디코드에서는 각 위치에서 서로 겹치지 않는 128토큰 프롬프트를 배치 크기만큼 꺼낸다.

```bash
export PYTHONPATH=.
mkdir -p results/local
python experiments/compact_moe_route/check_assignment.py
bench=experiments/compact_moe_route/bench_assignment.py

python "$bench" MODEL_DIR WIKITEXT_PARQUET results/local/assignment-pilot.csv --seeds 1 \
  --methods assignment assignment-tiled mixed-panel assignment-panel assignment-tiled-panel
python "$bench" MODEL_DIR WIKITEXT_PARQUET results/local/assignment-heldout.csv \
  --windows 6144 9216 --seeds 2 3 4 --methods assignment assignment-bitmap direct-slot \
  assignment-tiled mixed-panel assignment-panel assignment-tiled-panel
python "$bench" MODEL_DIR WIKITEXT_PARQUET results/local/slot-crossover.csv \
  --windows 12288 15360 --seeds 5 6 7 --tokens 1 2 4 8 16 32 \
  --methods assignment direct-slot in-kernel-grouped in-kernel-experts
python "$bench" MODEL_DIR WIKITEXT_PARQUET results/local/slot-decode.csv \
  --windows 18432 24576 --seeds 8 9 10 --tokens 1 2 4 8 16 32 --decode-batches \
  --methods vllm direct-slot in-kernel-grouped in-kernel-experts in-kernel-bitmap \
  fused-down-16 fused-down-32 fused-down-64
python "$bench" MODEL_DIR WIKITEXT_PARQUET results/local/cursor-decode.csv \
  --windows 30720 34816 --seeds 11 12 --tokens 2 4 8 16 --decode-batches \
  --methods vllm fused-down-16 cursor-down-4 cursor-plan-2 cursor-plan-4 cursor-plan-8 cursor-rank-4
```
