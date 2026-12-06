# 기존 2,048토큰 전문가 묶음으로 장문 상한을 재검증

[앞선 긴 프리필 실험](../README.ko.md)은 Granite 3.1에서 전문가 묶음을 568토큰으로 고정했다. 여기서는 기존의 8,192토큰 실험과 같은 2,048토큰 묶음, 전문가 예산, 늦은 scratch 할당 및 allocator를 사용했다. 전문가 FC1·FC2에 누적 정규화 공간을 사용하는 일정과 패널에서 정규화 값을 복원하는 일정을 각각 비교했다. attention 앞과 라우터 앞의 RMSNorm만 바꿨고 마지막 모델 출력 위치의 로짓, 토큰과 유효 KV는 별도 기준과 비트 일치했다. [실행 상태](status.csv) · [예약 피크와 지연](summary.csv) · [이전 전문가 스케줄](../../../norm-storage-rebuild/expanded-workspace/compact-rms/README.ko.md)

| Expandable 12 MiB · 7,042 MiB 상한 | FP32 작업 텐서 하나 | 정확한 warp RMSNorm | 양쪽의 실제 예약 피크 |
|---|---:|---:|---:|
| 누적 정규화 공간 | 274.92 ms | 261.59 ms | 7,030 MiB |
| FC2 패널에서 정규화 복원 | 272.39 ms | 256.82 ms | 7,030 MiB |

지연은 두 WikiText 입력의 CUDA Graph 중앙값이다. 같은 실측 피크에서 두 전문가 일정의 감소는 각각 4.85%·5.72%였다. 256행 타일 PyTorch는 7,042 MiB와 7,026 MiB에서 누적 입력 공간을 사용해 완료했으며 실제 예약 피크는 7,018 MiB였다. 7,026 MiB에서 전체 FP32 작업 공간 대조와 warp 경로 모두 변경하지 않은 RoPE가 24 MiB를 요청할 때 실패했다. 7,010 MiB에서는 모든 시도가 실패했다. 상한이 낮아질 때의 실행 가능성과 같은 피크에서의 시간 개선이 서로 다른 조건에서 관측됐다. [7,026 MiB 타일 원본](7026.prefix_2048.striped.csv)

`bcfc29f`에 [실험 패치](experiment.patch)를 적용한다. CUDA 정규화 라이브러리를 [같은 빌드 옵션](../../README.ko.md)으로 다시 만든다. `bench_retired_norm_model --tokens 8192 --budget 4.5 --control-budget 16.5 --tiled-route --sweep-chunks 2048 --donation-inplace --layer-scratch --slab-chunks 2048 --panel-rebuild-chunks 2048 --offsets 205824 268288`을 사용한다. `--compact-norm`, `--warp-norm-library LIBRARY`, `--stripe-rows 256`을 각각 지정한다. 실험별 `--only`와 예약 상한은 상태 CSV에 기록했다.

[정확한 FP16 RoPE와 Q·K 배치](exact-rope/README.ko.md)로 다음 예약 상한을 검증했다.
