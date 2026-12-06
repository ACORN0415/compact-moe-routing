# Azure 도착 시각에서 라우터 선택만 바꾼 대조

RTX 4090에서 실제 FP16 Granite 3.0과 OLMoE로 [Azure 도착 시각](../README.ko.md)을 재생했다. 두 경로에 같은 Q/K/V/O CTA당 2행, 어휘 CTA당 4행, 슬롯 전문가, 입장 및 KV 페이지 정책을 적용했다. 두 요청 이상을 함께 디코드할 때, 실험 경로는 기존 singleton GEMV 점수에 top-k와 softmax를 묶어 적용한다. 모델·입력마다 독립 프로세스의 A→B와 B→A를 한 번씩 실행했다. [같은 라우터의 커널 및 동시 작업 분석](../../router-selection/README.ko.md)

| 모델 · 오프셋 | 처리량 변화 두 반복 | 첫 토큰 p95 단축 중앙값 | 완료 p95 단축 중앙값 | native 예약 / 재생 NVML 피크 |
|---|---:|---:|---:|---:|
| Granite 3.0 · 114688 | +2.33%, +1.90% | +2.17 ms | +78.96 ms | 3,190 / 3,874 MiB |
| Granite 3.0 · 204800 | +0.11%, +0.15% | +1.11 ms | +66.24 ms | 3,190 / 3,800 MiB |
| OLMoE · 114688 | +0.09%, +0.35% | +5.89 ms | +12.20 ms | 14,940 / 15,600 MiB |
| OLMoE · 204800 | +2.80%, +1.42% | +39.61 ms | +42.11 ms | 14,942 / 15,536 MiB |

p95 단축의 양수는 지연 감소를 뜻한다. 가장 작은 처리량 개선은 0.09%였다. Granite 114688의 첫 반복에서는 첫 토큰 p95가 2.28 ms 늘었다. 모든 쌍에서 native 할당·예약 피크, 재생 구간 NVML과 전체 프로세스 NVML 피크가 같았다. 24개 요청의 p95를 프로세스별로 계산하고 쌍마다 차이를 냈다. [요청과 배치 분포 집계](summary.csv) · [반복별 차이](pairs.csv) · [단계 경계](phases.csv) · [NVML 샘플](nvml-samples.csv.gz)

시간 측정 16건의 전체 CPU 토큰열은 같은 모델·입력의 최초 실험과 일치했다. 실제 입장과 디코드 순서대로 다시 실행해 384개 요청의 첫 로짓, 후속 로짓·토큰 및 최종 유효 KV를 비교했다. 모든 검사가 통과했다. [시간 측정과 검증 원본](raw.csv.gz) · [실행 상태](status.csv)

`c0cb094`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. [앞 실험](../README.ko.md)의 명령과 오라클을 사용하고 두 경로에 모두 `--decode-gemv-library LIBRARY --decode-attention-rows 2 --decode-vocabulary-rows 4`를 사용한다. 실험 경로만 `--decode-router-selection batched`를 추가한다. [CUDA 라이브러리](../../../head/prefetch/README.ko.md) · [실험 패치](experiment.patch)
