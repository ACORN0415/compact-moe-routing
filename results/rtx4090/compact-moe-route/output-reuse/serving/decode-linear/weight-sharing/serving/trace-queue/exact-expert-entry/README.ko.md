# 정확한 잔차·RMSNorm 융합의 Azure 요청 재생

실제 FP16 Granite 3.0과 OLMoE로 RTX 4090에서 두 Azure 도착 구간을 재생했다. 두 경로는 같은 입장·KV 정책, 슬롯 전문가, QKV·O CTA당 2행, 어휘 출력 CTA당 4행과 [정확한 15단계 라우터 선택](../../router-selection/fused-exact/README.ko.md)을 사용한다. 두 요청 이상을 함께 디코드할 때 기존 요청별 잔차·RMSNorm을 [고정된 FP32 합산 순서의 융합 커널](../../router-selection/expert-entry-exact/README.ko.md)로 바꿨다. 각 모델과 입력에서 별도 프로세스로 두 경로를 실행하고 두 번째 반복에서는 순서를 뒤집었다.

| 모델 · 오프셋 | 출력 처리량 변화 · 반복 1 / 2 | 첫 토큰 p95 단축 · 반복 1 / 2 | 완료 p95 단축 · 반복 1 / 2 | Native 예약 / 재생 NVML 피크 |
|---|---:|---:|---:|---:|
| Granite 3.0 · 114688 | +2.02% / +3.53% | 2.10 / 11.22 ms | 74.65 / 120.14 ms | 3,190 / 3,874 MiB |
| Granite 3.0 · 204800 | +2.12% / −0.38% | 2.67 / 1.94 ms | 84.82 / 21.75 ms | 3,190 / 3,800 MiB |
| OLMoE · 114688 | +0.76% / +0.54% | 3.26 / 3.31 ms | 31.28 / 25.96 ms | 14,940 / 15,600 MiB |
| OLMoE · 204800 | +2.28% / +2.87% | 39.21 / 63.95 ms | 69.15 / 162.42 ms | 14,942 / 15,536 MiB |

도착 대기를 포함한 처리량은 여덟 쌍 중 일곱 쌍에서 늘었다. 각 프로세스의 24개 요청에서 계산한 첫 토큰·완료 p95는 두 지표 모두 여덟 쌍에서 낮았다. Native 할당·예약 피크, 타이밍 구간과 전체 프로세스의 NVML 피크는 각 쌍에서 같았다. 고정한 도착·입장 규칙에서도 실행 속도에 따라 실제 라운드의 요청 수가 달라질 수 있어 배치 분포를 함께 기록했다. [쌍별 결과](pairs.csv) · [배치와 피크](summary.csv) · [NVML 원본](nvml-samples.csv.gz) · [단계 경계](phases.csv)

타이밍 16회의 호스트 토큰열은 저장한 동일 입력 기준과 일치했다. 각 실행의 라운드를 그대로 재생해 총 384개 요청의 첫 로짓, 후속 로짓·토큰, 최종 유효 KV도 검증했다. 모든 요청이 통과했다. [타이밍·검증 원본](raw.csv.gz) · [실행 상태](status.csv)

`c0cb094`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. [Azure 융합 라우터 비교](../fused-router/README.ko.md)와 동일하게 두 경로 모두 `--decode-router-selection fused --fused-selector-library SELECTOR.so`를 사용한다. 실험 경로만 `--expert-entry-library ENTRY.so`를 추가한다. [잔차·RMSNorm 빌드](../../router-selection/expert-entry-exact/README.ko.md) · [실험 코드](experiment.patch)
