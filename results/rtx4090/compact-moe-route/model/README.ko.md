# 실제 모델 전체에서의 혼합 폭 라우팅

RTX 4090에서 Granite 3.0 1B A400M Instruct와 OLMoE-1B-7B-0924-Instruct의 전체 FP16 모델을 실행했다. 모든 MoE 레이어의 전문가 연산에 프로젝트의 direct Grouped GEMM과 순서 고정 병합을 사용했다. 모델의 임베딩, SDPA 어텐션, KV 캐시, 라우터, 정규화와 LM 헤드는 Transformers 경로를 사용했다. 레이아웃 사이의 실험 변수는 `prepare_route`의 Int32/혼합 폭이다. 모델과 WikiText 리비전은 [레이어 실험](../README.ko.md#재현)과 같다.

- 배치 1에서 두 WikiText 구간의 128·2,048토큰 프롬프트를 프리필하고, 그 KV 캐시로 greedy 디코드 32스텝을 실행했다. 마지막 위치의 로짓만 계산했다. 디코드 처리량은 첫 토큰을 선택한 뒤 실행한 32스텝을 기준으로 했다. 프리필에 첫 토큰 선택 시간은 포함하지 않았다.
- 처리량은 워밍업 후 동기화한 wall time으로 계산했다. CSV에 같은 구간의 CUDA 이벤트 시간도 기록했다. 두 레이아웃을 실행 순서를 섞어 구간당 5번 비교했다. 별도 프로세스에서 순서 시드를 바꿔 같은 실험을 반복했다. GPU는 다른 작업과 공유했고 클록은 고정하지 않았다.
- 피크는 단계 직전에 비어 있는 allocator 캐시를 반환하고 별도의 요청으로 측정했다. PyTorch의 할당 피크는 가중치를 포함한다. 디코드는 프롬프트 KV 캐시까지 상주한 상태에서 시작한다. 아래 요청 피크는 프리필과 디코드 중 큰 값이다. 추가 피크는 단계 시작 시 할당량을 뺀 값이며 원본 CSV에 있다.
- 모든 Int32/혼합 폭 비교에서 프리필 마지막 위치 로짓, 전체 greedy 토큰열, 마지막 디코드 스텝 로짓이 일치했다. 토큰별 중간 로짓은 저장하지 않았다.

## 피크 메모리

두 실행과 양쪽 입력 구간에서 같은 결과를 얻었다. 모든 요청에서 프리필이 최대 할당량을 결정했다.

| 모델 | 프롬프트 | 요청 할당 피크 Int32 → 혼합 폭 (B) | 감소 | 디코드 할당 피크 (양쪽, B) | 요청 예약 피크 (양쪽, B) |
|---|---:|---:|---:|---:|---:|
| Granite | 128 | 2,688,381,440 → 2,688,377,344 | 4 KiB | 2,686,089,728 | 2,707,423,232 |
| Granite | 2,048 | 2,846,696,960 → 2,846,631,424 | 64 KiB | 2,782,402,560 | 2,875,195,392 |
| OLMoE | 128 | 13,872,161,280 → 13,872,157,184 | 4 KiB | 13,868,745,728 | 14,025,752,576 |
| OLMoE | 2,048 | 14,251,169,280 → 14,251,103,744 | 64 KiB | 14,128,268,288 | 14,438,891,520 |

2,048토큰의 요청 할당 피크 감소율은 Granite **0.00230%**, OLMoE **0.000460%**다. 모든 레이어에서 인덱스를 압축하지만 레이어마다 임시 라우팅 배열을 소비하고 해제하므로, 요청 피크에는 관측된 64 KiB가 한 번 반영됐다. 단일 토큰 디코드 중 PyTorch 피크 할당량과 예약량은 모두 같았다.

## 처리량

경로별 토큰/초 중앙값을 `Int32 / 혼합 폭` 순서로 표시했다. 변화율은 같은 입력·반복의 비율을 먼저 계산한 뒤 10쌍의 중앙값을 구했다.

| 모델 | 프롬프트 | 단계 | 첫 실행 (tok/s) | 독립 재실행 (tok/s) | 쌍별 변화율 중앙값, 첫 실행 / 재실행 |
|---|---:|---|---:|---:|---:|
| Granite | 128 | 프리필 | 11,226 / 11,019 | 11,632 / 11,622 | −2.00% / +1.07% |
| Granite | 128 | 디코드 | 104.62 / 104.70 | 110.18 / 110.68 | +0.21% / +0.24% |
| Granite | 2,048 | 프리필 | 93,611 / 88,003 | 86,194 / 93,463 | −6.24% / +9.39% |
| Granite | 2,048 | 디코드 | 105.52 / 104.43 | 109.73 / 109.54 | −0.30% / −0.15% |
| OLMoE | 128 | 프리필 | 4,258 / 4,357 | 4,535 / 4,421 | −1.70% / −1.51% |
| OLMoE | 128 | 디코드 | 140.53 / 139.96 | 143.65 / 143.45 | −0.46% / −0.21% |
| OLMoE | 2,048 | 프리필 | 40,481 / 39,356 | 40,433 / 37,662 | −4.91% / −7.98% |
| OLMoE | 2,048 | 디코드 | 134.50 / 134.77 | 134.99 / 135.22 | +0.80% / −0.17% |

디코드의 쌍별 변화율 중앙값은 모든 조건에서 1% 이내였다. Granite 프리필은 재실행에서 변화 방향이 바뀌었다. OLMoE 2,048토큰 프리필의 중앙값은 두 번 모두 낮았으나, 개별 쌍의 변화율 범위는 각각 −14.55%~+13.11%, −13.58%~+10.52%였다. 아래 Nsight 타임라인에서도 전문가 커널 시간의 변화 방향이 구간 및 allocator 상태에 따라 달라졌다.

[Granite CSV](granite.csv) · [Granite 재실행 CSV](granite-rerun.csv) · [OLMoE CSV](olmoe.csv) · [OLMoE 재실행 CSV](olmoe-rerun.csv). 각 CSV 옆 JSON에 CUDA/PyTorch 환경과 모델 파일 해시를 기록했다.

## Nsight Systems

Nsight Systems 2024.4.2로 같은 두 입력 구간의 2,048토큰 프리필과 이어지는 4개 디코드 스텝을 별도 캡처했다. 요청 단계와 MoE 호출을 NVTX로 표시하고 CUDA 커널 및 장치 할당 이벤트를 수집했다. 프로파일러가 개입한 시간은 위 처리량에 포함하지 않았다. [Nsight CSV](nsight.csv) · [NVIDIA Nsight Systems 사용 설명서](https://docs.nvidia.com/nsight-systems/UserGuide/)

| 모델 | 프리필 장치 할당 피크 (빈 allocator 캐시, 양쪽) | 새 장치 할당 (양쪽, 프리필 / 디코드) | 워밍업 프리필 GPU 커널 시간 합 (Int32 / 혼합 폭) |
|---|---:|---:|---:|
| Granite | 2,879,521,792 B | 7 / 2 | 22.77 / 20.51 ms |
| OLMoE | 14,447,412,224 B | 12 / 6 | 53.65 / 51.80 ms |

장치 피크는 캡처 시작 시 이미 존재한 장치 할당과 이후 CUDA 할당·해제 이벤트로 계산했다. CUDA 컨텍스트 전체 오버헤드와 다른 프로세스의 VRAM은 포함하지 않았다. PyTorch 내부 텐서가 같은 allocator 블록을 사용하면 Nsight 장치 할당 피크는 변하지 않는다. 빈 캐시 조건에서 디코드 장치 피크도 Granite 2,833,384,448 B, OLMoE 14,418,052,096 B로 양쪽이 같았다. 워밍업 시간 열은 두 입력 구간의 중앙값이며 여러 GPU 커널의 실행 시간을 합했다. CSV의 route 커널 합계는 프로젝트의 라우팅 커널만 포함하며, 준비에 사용되는 PyTorch 정렬은 전체 커널 합계에 들어간다.

원본 타임라인과 SQLite는 `results/local/nsight-model/`에 있다.

## 재현

저장소 루트에서 [레이어 실험의 다운로드 명령](../README.ko.md#재현)으로 입력을 준비한 뒤 같은 CUDA 환경에서 실행한다.

```bash
export PYTHONPATH=.
nsys=/usr/local/cuda-12.6/bin/nsys
corpus=results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet
bench=experiments/compact_moe_route/bench_model.py
out=results/local/nsight-model
mkdir -p "$out"

for name in granite olmoe; do
  if [ "$name" = granite ]; then
    model=results/local/granite-input/model
  else
    model=results/local/olmoe-input
  fi
  python "$bench" "$model" "$corpus" "$out/$name-timing.csv"
  python "$bench" "$model" "$corpus" "$out/$name-rerun.csv" --seed 29
  "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --cuda-memory-usage=true --capture-range=cudaProfilerApi --capture-range-end=stop \
    --export=sqlite --output="$out/$name" \
    python "$bench" "$model" "$corpus" "$out/$name-trace.csv" --nsight --prompts 2048 --steps 4
done
python experiments/compact_moe_route/summarize_nsys_model.py \
  "$out/nsight.csv" "$out/granite.sqlite" "$out/olmoe.sqlite"
```
