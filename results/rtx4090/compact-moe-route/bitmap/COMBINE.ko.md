# 양방향 비트맵의 병합 지연 실험

Granite와 OLMoE의 실제 FP16 전문가 출력과 WikiText 라우팅을 사용했다. 같은 FC2 출력을 그대로 전달해 병합을 잰 뒤, 출력 배치를 바꾸는 후보는 FC2와 전체 전문가 경로까지 별도로 잰다. RTX 4090의 다른 작업을 중단하거나 GPU 클록을 고정하지 않았다. 결과의 기준 코드는 커밋 `8ab142e`다.

## 비교한 방식

- 기존 비트맵 병합에서 CTA가 한 토큰의 출력 128·256·512·1,024열을 한 번에 처리하도록 바꿨다. 한 CTA의 순위 조회가 더 많은 출력 열에 쓰인다. warp 수 1·2·4를 비교했다.
- top-k의 순위를 한꺼번에 읽는 방식과 전문가 출력 행까지 한꺼번에 읽는 방식을 시험했다. FP32 FMA의 top-k 순서는 그대로 유지했다. 명시적 역위치에도 같은 실행 방식을 적용했다.
- 여러 토큰을 한 CTA에서 처리하고 각 warp가 독립 토큰을 맡는 Gluon 레이아웃, lane당 연속 원소 수, FC2 출력 읽기의 L1 우회 설정을 비교했다. [Triton Gluon 레이아웃 문서](https://triton-lang.org/main/getting-started/tutorials/gluon/layouts.html)
- 비트맵을 사용하는 FC2가 결과를 전문가 순서 대신 원래 토큰·슬롯 순서 또는 슬롯·토큰 순서로 직접 기록하는 방법도 구현했다. 병합은 순열을 읽을 필요가 없어진다. FC2에서 주소를 계산하는 비용과 새로운 쓰기 순서는 전체 전문가 경로에 포함했다.

## 같은 출력을 반복해 읽는 병합

development 구간에서 후보를 탐색하고, validation 구간 세 레이어를 두 독립 프로세스에서 다른 교차 순서로 다시 쟀다. 16회 CUDA Graph 재실행을 7묶음 측정했다. 두 실행 각각 레이어별 중앙값을 다시 집계한 값이다. 모든 조합에서 FP16 출력을 비트 단위로 확인했다.

| 모델·토큰 | 명시적 역위치 256열 (µs) | 비트맵 256열 (µs) | 비트맵 1,024열 (µs) | 256열 비트맵 대비 쌍별 감소율 |
|---|---:|---:|---:|---:|
| Granite 512 | 3.59 / 3.58 | 4.43 / 4.42 | 3.97 / 3.97 | 10.37% / 10.58% |
| Granite 2,048 | 9.02 / 9.02 | 11.13 / 11.11 | 9.54 / 9.67 | 14.29% / 12.64% |
| OLMoE 512 | 5.44 / 5.44 | 6.53 / 6.46 | 5.80 / 5.82 | 11.54% / 9.96% |
| OLMoE 2,048 | 23.99 / 31.04 | 26.11 / 34.56 | 21.63 / 30.72 | 13.05% / 11.11% |

Granite에서 1,024열 비트맵은 2,048토큰의 명시적 역위치보다 여전히 약 6~7% 느렸다. OLMoE 2,048토큰은 실행 간 편차가 커 순위를 일반화하기 어렵다. 병렬 조회, 행 사전 로드, warp별 토큰 배치에서는 두 모델과 크기에 걸쳐 1,024열 기본 순서보다 안정적으로 낮은 지연을 보이지 않았다.

[Granite 탐색](granite-combine-tune.csv) · [OLMoE 탐색](olmoe-combine-tune.csv) · [Granite warp 탐색](granite-combine-warp-tune.csv) · [OLMoE warp 탐색](olmoe-combine-warp-tune.csv) · [Granite 검증 1](granite-combine-validation-103.csv) · [Granite 검증 2](granite-combine-validation-157.csv) · [OLMoE 검증 1](olmoe-combine-validation-103.csv) · [OLMoE 검증 2](olmoe-combine-validation-157.csv)

## 출력 버퍼를 교대로 읽으면 폭 조정의 효과가 거의 사라졌다

2,048토큰의 같은 값을 네 개의 별도 FC2 출력 버퍼에 복제하고, 한 그래프 안에서 버퍼를 번갈아 읽었다. 읽는 주소 범위는 Granite 128 MiB, OLMoE 256 MiB다. 표는 네 번의 병합을 수행한 그래프 시간에서 병합 한 번의 시간을 구한 값이다. 이 실험은 결과가 한 버퍼에 반복해서 접근할 때의 캐시 재사용에 의존하는지 확인한다.

| 모델 | 명시적 역위치 256열 | 비트맵 256열 | 비트맵 1,024열 |
|---|---:|---:|---:|
| Granite | 41.23 µs | 41.49 µs | 41.44 µs |
| OLMoE | 80.70 µs | 80.94 µs | 80.99 µs |

[Granite 순환 읽기](granite-combine-rotating.csv) · [OLMoE 순환 읽기](olmoe-combine-rotating.csv)

## FC2에서 직접 출력 재배치는 이득을 옮겼다

아래는 같은 실험의 2,048토큰 중앙값이다. 비트맵의 FC2 전문가 순서 출력과, 슬롯·토큰 순서로 쓰는 후보를 비교했다. 두 번째 방법은 병합의 역위치 조회를 제거하지만 FC2에 주소 계산을 더한다. 재배치한 FC2 배열과 마지막 FP16 결과 둘 다 비트 단위로 확인했다. 최종 전문가 지연의 크기와 방향은 이 모델들의 반복 측정 산포 안에 있었으므로 우위가 확인될 때까지 기본값으로 선택하지 않았다.

| 모델 | FC2 출력 배치·병합 열 | 병합 (µs) | 전체 전문가 (µs) |
|---|---|---:|---:|
| Granite | 전문가 순서·1,024열 | 9.43 | 402.88 |
| Granite | 슬롯 순서·256열 | 9.73 | 402.72 |
| OLMoE | 전문가 순서·1,024열 | 24.09 | 2,052.67 |
| OLMoE | 슬롯 순서·1,024열 | 23.20 | 1,957.76 |

[Granite 출력 배치 탐색](granite-combine-slot-sweep.csv) · [OLMoE 출력 배치 탐색](olmoe-combine-slot-sweep.csv) · [Granite 첫 출력 재배치](granite-combine-slot-output.csv) · [OLMoE 첫 출력 재배치](olmoe-combine-slot-output.csv)

## 실제 모델 프리필의 병합 커널

Nsight Systems의 `route_combine` NVTX 범위 안에서 시작된 CUDA 호출의 correlation ID를 GPU 커널과 연결했다. 초기 캡처 뒤 두 WikiText 구간에서 각 4회씩 새 프로세스로 재실행했다. 표는 2,048토큰 요청 8개의 레이어별 병합 커널 중앙값을 다시 집계한 수치다. Nsight를 켠 전체 요청 시간은 비교에서 뺐다. FP16 마지막 로짓은 모두 비트 단위로 일치했다.

| 모델 | 명시적 역위치 256열 | 비트맵 256열 | 비트맵 1,024열 |
|---|---:|---:|---:|
| Granite | 10.87 µs | 12.67 µs | 11.50 µs |
| OLMoE | 69.31 µs | 69.93 µs | 69.48 µs |

Granite에서 병합 커널 중앙값이 약 9% 줄었다. OLMoE에서 차이는 1% 미만이었다. 일부 개별 GPU 이벤트의 지속 시간이 크게 튀어서 전체 합계와 최댓값도 CSV에 그대로 남겼다. 측정만으로 이 이상치의 원인을 특정할 수는 없다. 비트맵의 준비·상주 메타데이터 크기는 병합의 열 폭을 바꿔도 같다. [Nsight 범위별 CSV](combine-nsight.csv)

## 재현

[입력과 환경 준비](README.ko.md#재현) 후 저장소 루트에서 실행한다. `model`을 OLMoE 경로로 바꾸면 동일한 비교를 수행한다.

```bash
export PYTHONPATH=.
model=results/local/granite-input/model
corpus=results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet
out=results/local/bitmap-combine
bench=experiments/compact_moe_route/bench_bitmap_combine.py
mkdir -p "$out"

python "$bench" "$model" "$corpus" "$out/tune.csv" --split development
python "$bench" "$model" "$corpus" "$out/warp-tune.csv" --split development --warp-sweep --seed 119
for seed in 103 157; do
  python "$bench" "$model" "$corpus" "$out/validation-$seed.csv" --split validation --seed "$seed" \
    --finalists explicit:serial:256:4 explicit:serial:256:1 explicit:parallel_ranks:256:4 explicit:warp1:512:4 \
      bitmap:serial:256:4 bitmap:serial:1024:4 bitmap:warp2:512:4 bitmap:warp8:512:8
done
python "$bench" "$model" "$corpus" "$out/rotating.csv" --sizes 2048 --split validation --seed 179 --sources 4 \
  --finalists explicit:serial:256:4 explicit:parallel_ranks:256:4 explicit:warp1:512:4 \
    bitmap:serial:256:4 bitmap:serial:1024:4 bitmap:warp2:512:4 bitmap:warp8:512:8
python experiments/compact_moe_route/bench_bitmap.py "$model" "$corpus" "$out/slot-sweep.csv" \
  --seed 131 --sizes 2048 --combine-blocks 1024 --slot-output --slot-sweep
/usr/local/cuda-12.6/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite --output="$out/model" \
  python experiments/compact_moe_route/bench_bitmap_model.py "$model" "$corpus" "$out/model.csv" \
    --nsight --sizes 2048 --wider-combine --trace-repeats 4 --seed 71
python experiments/compact_moe_route/summarize_bitmap_combine_trace.py "$out/nsight.csv" "$out/model.sqlite"
```
