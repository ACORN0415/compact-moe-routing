# 출력 재사용 프리필의 토큰 묶음과 FC2 패널 폭 공동 결정

기존 재사용 경로는 미기록 출력의 크기에 따라 묶음 길이를 결정하면서 FC2 패널 폭을 유지했다. 이번에는 묶음별로 열 폭도 함께 선택했다. 두 경로는 동일한 라우팅, FC1·FC2와 top-k 순서 고정 병합을 호출한다. [기존 재사용 방식](../README.ko.md) · [스케줄 구현](../../../../../experiments/compact_moe_route/workspace_output.py)

## 계획과 대조군

FC2의 최소 열 폭에서 두 배씩 넓혀 은닉 폭까지 후보를 만든다. 각 다음 위치와 열 폭에 대해, 기존 네 가지 버퍼 배치에서 들어가는 최대 묶음 길이를 이분 탐색한다. 끝에서 시작점으로 돌아오는 동적 계획법은 `λ × 묶음 수 + FC2 패널 수`가 최소인 일정을 선택한다. 동점에서는 묶음 수가 작은 일정을 택한다. `λ`는 묶음당 한 번 수행하는 라우팅과 FC1 실행의 상대 비용을 반영하는 정수 가중치다. 패널 하나마다 FC2와 병합을 각각 한 번 실행한다. 이 비용식은 지연의 대리 목적이며 실제 커널 시간은 GPU에서 별도로 측정했다.

고정 열 폭마다 최대 묶음만 검사해도 이 목적에서 최적인 일정을 구할 수 있다. 같은 열 폭으로 더 앞까지 처리하면 이후 묶음에서 이미 처리한 토큰을 제거할 수 있다. 잘라낸 묶음의 끝 위치를 유지하면 미기록 출력 크기가 유지되고 요구 공간이 감소한다. 이 과정에서 추가 커널 호출은 생기지 않는다. 별도 대조인 **폭 확대**는 원래 재사용 일정의 모든 토큰 경계를 유지하면서 묶음마다 가능한 가장 큰 열 폭을 사용한다.

작은 형상의 모든 토큰 경계와 열 폭을 전수 열거해 목적값과 묶음 수를 비교했다. 홀수 패널 폭을 포함하는 CUDA Graph에서 라우팅 ID, 은닉 입력과 확률을 바꾸고 같은 FP16 전문가 출력이 나오는지도 확인했다. [검사 코드](../../../../../experiments/compact_moe_route/check_output_workspace.py)

## RTX 4090 결과

2,048토큰 FP16 WikiText 프리필에서 첫 구간의 세 실제 레이어로 후보를 골랐다. Granite 4.5 MiB에서는 `λ=16`, OLMoE 8.5 MiB에서는 `λ=32`가 선택됐다. 최소 열 폭은 128, GEMM M 타일은 두 모델 모두 16이다. 검증 구간은 별도 프로세스 2회 × 레이어 3개다. 모델별 실제 입력 구간은 기존 [체크포인트 실험](../../README.ko.md)에서 사용한 두 WikiText 구간이다. 아래 지연 변화는 같은 입력·레이어·프로세스의 쌍별 변화율 중앙값이다.

| 모델 | 정책 | 토큰 묶음 | 병합 호출/레이어 | 레이어 GPU 지연 중앙값 | 기존 재사용 대비 쌍별 변화 | 개선 쌍 |
|---|---|---:|---:|---:|---:|---:|
| Granite | 기존 128열 재사용 | 15 | 120 | 2.948 ms | — | — |
| Granite | 같은 묶음에서 폭 확대 | 15 | 89 | 2.882 ms | −2.17% | 5/6 |
| Granite | 가변 폭 공동 계획 | 15 | 82 | 2.835 ms | −5.35% | 4/6 |
| OLMoE | 기존 256열 재사용 | 19 | 152 | 25.700 ms | — | — |
| OLMoE | 같은 묶음에서 폭 확대 | 19 | 125 | 25.292 ms | −1.93% | 5/6 |
| OLMoE | 가변 폭 공동 계획 | 18 | 136 | 24.375 ms | −4.33% | 6/6 |

선택된 두 경로는 레이어 실측 추가 피크의 상한을 만족했다. Granite의 최대 실측 추가 피크는 기존 및 가변 폭 모두 4,717,056 B였다. OLMoE는 8,909,312 B에서 8,905,216 B로 바뀌었다. 가장 적은 패널 수만 택하는 `λ=0`은 더 많은 묶음 때문에 개발 입력에서 두 모델 모두 느렸다. 전체 레이어 CSV의 99행에서 같은 M 타일의 프로젝트 무제한 Int32 전문가 출력과 비트 단위로 일치했다.

| 모델 | 기존 재사용 → 공동 계획 전체 프리필 중앙값 | 쌍별 프리필 지연 감소 | 개선 쌍 | 두 경로의 전체 모델 할당 피크 |
|---|---:|---:|---:|---:|
| Granite | 145.897 → 107.813 ms | 25.91% | 8/8 | 2,808,398,848 B |
| OLMoE | 435.405 → 414.965 ms | 4.46% | 8/8 | 14,183,494,656 B |

배치 1이며 attention과 KV 캐시를 유지했다. 모델별 두 입력 구간에서 4회씩 순서를 섞어 동기화 지연을 측정하고, 별도 반복에서 할당 피크를 수집했다. 모델의 마지막 위치 FP16 로짓은 무제한 경로와 비트 단위로 일치했다. 공유 GPU의 한 전체 모델 실행에서 측정한 수치다.

Nsight Systems에서 모델별 두 구간 × 두 반복을 별도 캡처했다. 모든 레이어의 병합 GPU 커널 실행 시간 합계는 Granite에서 3.917 → 2.754 ms, OLMoE에서 3.254 → 2.929 ms였다. 같은 요청에서 쌍별 감소율 중앙값은 각각 29.67%, 10.05%였고 두 모델 모두 4쌍 모두 개선됐다. 병합 호출 수는 Granite 2,880 → 1,968회, OLMoE 2,432 → 2,176회였다. [요청별 Nsight CSV](combine-nsight.csv)

- Granite [개발 CSV](granite-development.csv) · [검증 223](granite-validation-223.csv) · [검증 227](granite-validation-227.csv) · [전체 모델 CSV](granite-model.csv).
- OLMoE [개발 CSV](olmoe-development.csv) · [검증 223](olmoe-validation-223.csv) · [검증 227](olmoe-validation-227.csv) · [전체 모델 CSV](olmoe-model.csv).

## 재현

[기존 벤치마크 준비](../README.ko.md#재현)와 동일한 모델·WikiText를 사용한다. `adaptive16:128:16`은 묶음 가중치 16, 최소 패널 폭 128, M 타일 16이다. `widen`은 같은 최소 폭으로 계획한 묶음 경계를 고정한다. 개발 실험은 `--seed 211 --samples 5 --replays 3`, 검증은 `--seed 223`과 `227` 각각에 `--samples 7 --replays 4`를 사용했다. 개발 후보는 고정 폭 재사용 M16(기존 폭, 은닉 폭), 폭 확대 M16(128 및 기존 폭), 적응형 M16(λ=0·2·4·8·16·32)과 M32(λ=16)였다.

```bash
export PYTHONPATH=.
corpus=results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet
model=results/local/granite-input/model
out=results/local/panel-schedules
mkdir -p "$out"
python -m experiments.compact_moe_route.bench_output_workspace \
  "$model" "$corpus" "$out/granite-validation-223.csv" --split validation --budgets 4.5 \
  --seed 223 --samples 7 --replays 4 --candidates reuse:128:16 widen:128:16 adaptive16:128:16
python -m experiments.compact_moe_route.bench_output_workspace_model \
  "$model" "$corpus" "$out/granite-model.csv" --budget 4.5 \
  --candidates fixed:256:32 reuse:128:16 adaptive16:128:16 --repeats 4
```

OLMoE는 `results/local/olmoe-input`, 8.5 MiB, `fixed:128:32`, `reuse:256:16`, `widen:256:16`, `adaptive32:128:16`을 사용한다. Nsight는 [기존 캡처 명령](../README.ko.md#nsight-systems-캡처)의 전체 모델 후보에 선택된 적응형 일정을 추가하고 `--repeats 2 --seed 229`로 실행한다.
