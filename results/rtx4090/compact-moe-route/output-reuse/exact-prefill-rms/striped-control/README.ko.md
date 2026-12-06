# FP32 작업 공간을 타일로 줄인 정확한 PyTorch 대조

프롬프트 전체의 FP32 작업 텐서를 작은 행 묶음으로 분할했다. 마지막 FP16 출력과 FP32 작업 공간 하나를 확보하고, 같은 텐서에서 제곱, FP32 평균과 역 RMS, FP16 변환, 학습된 가중치 곱을 수행한다. 모델 전체에서 FP32 공간을 순서대로 재사용한다. 2,048토큰과 128·256·512행을 사용했다. 이 행 수에서 원래 프롬프트와 같은 warp 내부 평균 축소를 선택했다. 두 실제 프롬프트에서 마지막 FP16 로짓, 첫 토큰과 전체 유효 KV의 비트 일치를 검사했다. [Granite](granite.csv) · [Granite 3.1](granite31.csv) · [OLMoE](olmoe.csv) · [쌍별 집계](paired-summary.csv)

| 모델 · 독립 예약 상한 | 타일 PyTorch | warp 정규화 |
|---|---|---|
| Granite 3.0 · 2,732 MiB | 128·256·512행 모두 완료 | 완료 |
| Granite 3.1 · 6,524 MiB | 128행 완료 · 256·512행 실패 | 완료 |
| OLMoE · 13,714 MiB | 세 행 크기 모두 실패 | 실패 |
| OLMoE · 13,726 MiB | 세 행 크기 모두 완료 | 완료 |

Granite 3.1에서 128행 PyTorch와 warp 정규화만 적용한 경로의 실제 예약 피크는 둘 다 6,516 MiB였다. 각 실행에서 두 프롬프트를 두 번씩 재생한 지연 중앙값은 90.88→70.12 ms였다. 같은 상한에서 정확한 PyTorch 대조도 실행 가능했고, 측정한 차이는 동일 실제 피크의 실행 시간이다. [Granite 3.1 타일 원본](granite31.6524.128.striped.cap.csv) · [같은 상한의 warp 원본](../released/granite31.6524.warp_norm.cap.csv) · [전체 시도](status.csv)

[기존 실험 코드](../README.ko.md)에서 `bench_exact_prefill_norm_model --include-striped --stripe-rows 256`을 사용한다. 독립 예약 상한에는 `--only striped --stripe-rows 128|256|512 --native-cap-mib MIB`를 전달한다.

[실행 순서를 뒤집은 동일 피크 대조](counterbalanced/README.ko.md)를 새 프롬프트로 반복했다.
