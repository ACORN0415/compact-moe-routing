# 비교 양쪽의 FP32 RMSNorm 임시 버퍼 재사용

Granite 3.1 3B의 FP16 8,192토큰 프리필에서 attention 전과 전문가 라우터 전의 RMSNorm에 같은 변경을 적용했다. FP32 작업 공간에 제곱을 쓰고 평균과 역 RMS를 구한 다음, 작업 공간을 원래 residual에서 다시 채워 스케일을 곱한다. 원래 모델과 같은 FP32 평균·역 RMS 및 FP16 변환을 유지한다. 이 실행에서는 48 MiB의 FP32 제곱 텐서를 별도로 유지하던 구간이 사라졌다.

RTX 4090의 별도 전체 위치 eager 대조와 Graph A→B→A에서 출력과 KV는 비트 일치했다. 상한을 두지 않은 eager의 예약 피크는 7,459,569,664→7,384,072,192 B로 72 MiB 낮아졌다. 같은 실행에서 2,048토큰의 묶음을 쓴 패널 복원과 저장소 유지의 eager 할당 피크는 모두 178,422,272 B 증가였다. 여러 경로를 함께 올린 Graph 피크는 개별 경로의 차이로 사용하지 않았다.

## 새 프로세스의 예약 상한

| 할당기와 상한 | 누적 RMSNorm | 전체 저장소 유지 | FC2 패널에 복원 |
|---|---:|---:|---:|
| Expandable 12 MiB · 7,042 MiB | 완료 | 완료 | 완료 |
| Expandable 12 MiB · 7,044, 7,052 MiB | 모두 완료 | 모두 완료 | 모두 완료 |
| 기본 native · 7,088, 7,120 MiB | 모두 OOM | 모두 OOM | 모두 OOM |
| 기본 native · 7,164 MiB | 완료 | 완료 | 완료 |

먼저 실행한 7,042 MiB의 기존 RMSNorm 경로는 캡처 중 48 MiB 할당에서 실패했다. 새 RMSNorm을 양쪽에 적용한 이 상한에서 세 경로 모두 7,371,489,280 B의 같은 예약 피크로 맞췄다. 검증 입력 205824 및 268288의 프리필 시간은 누적 265.278·264.632 ms, 저장소 유지 264.823·263.903 ms, 패널 복원 264.288·263.398 ms였다. 낮은 상한에서의 성공은 공통 RMSNorm 변경으로 얻었으며, 새 경로만의 효과가 아니었다.

`bcfc29f`에 `git apply --unidiff-zero experiment.patch`를 적용한다. `bench_retired_norm_model`에 `--tokens 8192 --budget 4.5 --control-budget 16.5 --tiled-route --sweep-chunks 2048 --donation-inplace --layer-scratch --compact-norm --slab-chunks 2048 --panel-rebuild-chunks 2048 --offsets 205824 268288`을 사용하고, 상한마다 원본 `status.csv`의 `--only`와 `--native-cap-mib`를 적용한다. `PYTORCH_ALLOC_CONF=backend:native,expandable_segments:True,large_segment_size_mb:12`는 expandable 쪽 설정이다.
