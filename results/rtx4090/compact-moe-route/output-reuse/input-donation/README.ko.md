# 마지막 사용이 끝난 정규화 입력을 반환 버퍼로 사용하는 MoE

Granite와 OLMoE의 고정 Transformers 버전에서, 디코더는 attention 뒤 residual을 보관하면서 별도로 RMSNorm 결과를 만든다. 라우터가 정규화 결과를 읽은 뒤 전문가 FC1이 각 토큰 묶음을 마지막으로 읽는다. 명시적으로 입력 소유권을 넘긴 경로에서는 FC1이 완료된 묶음의 행에 FC2 가중 병합의 결과를 직접 쓴다. 아직 읽지 않은 입력 뒤쪽은 계속 살아 있으므로 두 임시 버퍼는 외부에 둔다. 일반 입력 보존 경로는 기존과 같다. [구현](../../../../../experiments/compact_moe_route/workspace_output.py) · [모델 연결](../../../../../experiments/compact_moe_route/bench_output_workspace_model.py)

입력과 출력의 저장 공간을 공유하는 실행은 XLA의 버퍼 기부와 vLLM의 in-place MoE에도 있다. 여기서 검증한 차이는 이 소유권 계약을 같은 예산의 FC1·FC2 분할과 결합해, 두 공개 체크포인트의 전문가 출력과 전체 로짓을 동일한 FP16 연산 순서에서 검증한 점이다. 실행 범위는 별도 스트림이나 훅에서 해당 RMSNorm 입력을 계속 읽지 않는 추론 호출이다. [XLA 버퍼 기부](https://openxla.org/xla/aliasing) · [vLLM in-place MoE](https://docs.vllm.ai/en/v0.10.2/api/vllm/model_executor/layers/fused_moe/fused_moe.html)

## 같은 예산의 레이어 비교

RTX 4090, 2,048토큰, FP16. 개발 입력에서 M16·32와 128·256·512·H열을 탐색하고, 검증 입력의 3개 레이어를 별도 프로세스 두 번 측정했다. 표는 직전 [가변 패널 일정](../panel-schedules/README.ko.md) 대비 결과다. 레이어에서 입력을 넘기는 CUDA Graph는 원본에서 매번 입력을 복사하는 작업까지 타이밍에 포함한다. 그 원본과 함께 미리 할당한 복사 대상은 추가 피크에서 제외되는 상주 입력이며, 전체 모델의 RMSNorm은 복사 없이 입력을 생성한다.

| 모델 | 레이어 예산 | FC1 묶음 | 전문가 GPU 시간 중앙값 | 쌍별 감소율 | 개선 쌍 |
|---|---:|---:|---:|---:|---:|
| Granite | 4.5 MiB | 15 → 5 | 2.909 → 1.280 ms | 56.16% | 6/6 |
| OLMoE | 8.5 MiB | 18 → 5 | 24.527 → 7.782 ms | 67.51% | 6/6 |

Granite 선택은 128열/M32, OLMoE 선택은 256열/M16이다. Granite의 M16 대조에서도 쌍별 GPU 시간 감소 중앙값은 53.15%였다. 같은 토큰 경계·열 폭·M 타일에서 입력 보존을 위해 별도 출력만 할당하는 대조군은 Granite 8,911,360 B, OLMoE 17,293,824 B였다. 입력을 넘기면 각각 4,717,056 B, 8,905,216 B로 줄었다. 차이는 정확히 FP16 출력 한 개의 크기다. 대조군의 실측 피크는 레이어 예산을 초과한다.

레이어의 모든 FP16 출력을 같은 타일의 무제한 프로젝트 경로와 비교했다. 별도 검사는 입력을 복원하는 CUDA Graph 재실행에서 은닉값·라우팅 ID·확률을 바꾸고, 반환 텐서가 실제로 전달받은 입력의 저장 공간과 같으며 대조군이 원본을 보존하는지 확인했다. [검사](../../../../../experiments/compact_moe_route/check_output_workspace.py)

## 전체 모델 프리필

모든 전문가 레이어에 같은 정책을 적용하고 배치 1, SDPA, KV 캐시를 유지했다. 두 프로세스 × 두 입력 구간 × 네 반복의 동기화 wall time이며, 별도 메모리 반복에서 전체 할당 피크를 측정했다. 두 입력 구간의 **모든 2,048 위치의 FP16 로짓**이 무제한 경로와 일치했다. 전체 로짓 비교는 타이밍 및 피크 측정과 분리했고, 그 뒤의 모든 측정에서도 마지막 위치 로짓 일치를 검사했다.

| 모델 | 가변 패널 계획 → 입력 버퍼를 넘기는 방식 | 처리량 중앙값 | 쌍별 지연 감소 | 개선 쌍 | 두 경로의 모델 전체 할당 피크 |
|---|---:|---:|---:|---:|---:|
| Granite | 106.439 → 55.150 ms | 19,241 → 37,135 tok/s | 48.39% | 16/16 | 2,808,398,848 B |
| OLMoE | 415.507 → 148.511 ms | 4,929 → 13,790 tok/s | 64.11% | 16/16 | 14,183,494,656 B |

같은 묶음의 입력 보존 대조군도 모델 전체 피크는 같았고 지연 중앙값은 55.397·149.534 ms였다. 전문가 호출 자체의 차이는 모델의 전체 피크에 드러나지 않았다. 무제한 기준은 25.773·56.428 ms였고 피크는 각각 36.52·64.53 MiB 높았다.

별도 Nsight Systems 캡처의 모든 전문가 레이어에서, 가변 패널 계획 대비 병합 GPU 시간 합계 중앙값은 Granite 2.741 → 1.460 ms, OLMoE 2.907 → 1.051 ms였다. 병합 호출 수는 각각 1,968 → 960회, 2,176 → 640회였다. [요청별 Nsight CSV](combine-nsight.csv)

- Granite [개발](granite-development.csv) · [검증 241](granite-validation-241.csv) · [검증 251](granite-validation-251.csv) · [전체 263](granite-model-263.csv) · [전체 269](granite-model-269.csv).
- OLMoE [개발](olmoe-development.csv) · [검증 241](olmoe-validation-241.csv) · [검증 251](olmoe-validation-251.csv) · [전체 263](olmoe-model-263.csv) · [전체 269](olmoe-model-269.csv).

## 재현

[모델과 입력 준비](../README.ko.md#재현) 후 기존 벤치마크에 `donate:128:32`(Granite) 또는 `donate:256:16`(OLMoE)을 후보로 추가한다. 레이어 벤치마크에서 `--ablation`을 지정하면 같은 묶음의 입력 보존 경로도 비교한다. 전체 모델 벤치마크는 `donate`가 있을 때 이 대조를 함께 실행한다. 시드 239의 개발 실행에는 `--samples 5 --replays 4`, 시드 241·251의 검증에는 `--samples 7 --replays 4`를 사용했다. 전체 모델은 시드 263·269에서 `--repeats 4`, [Nsight 캡처](../README.ko.md#nsight-systems-캡처)는 시드 271에서 `--repeats 2`다.

```bash
export PYTHONPATH=.
model=results/local/granite-input/model
corpus=results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet
out=results/local/input-donation
mkdir -p "$out"
python -m experiments.compact_moe_route.bench_output_workspace_model \
  "$model" "$corpus" "$out/granite-263.csv" --budget 4.5 --seed 263 --repeats 4 \
  --candidates fixed:256:32 reuse:128:16 adaptive16:128:16 donate:128:32
```

OLMoE의 전체 비교는 `results/local/olmoe-input`, 8.5 MiB, `fixed:128:32 reuse:256:16 adaptive32:128:16 donate:256:16`이다.
