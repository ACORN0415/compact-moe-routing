# Azure 도착 시각에서 정확한 라우터 융합의 효과

RTX 4090의 실제 FP16 Granite 3.0과 OLMoE로 두 Azure 도착 구간을 재생했다. 두 경로에서 QKV·O CTA당 2행과 어휘 출력 CTA당 4행, singleton 라우터 GEMV, 직접 슬롯 전문가, KV 배치와 입장 정책을 고정했다. 기존 PyTorch 배치 top-k·정렬·softmax를 [정확한 15단계 융합 선택기](../../router-selection/fused-exact/README.ko.md)로 바꿨다. 각 모델과 입력에서 별도 프로세스로 두 경로를 실행하고 두 번째 반복에서는 순서를 뒤집었다.

| 모델 · 오프셋 | 처리량 변화 · 반복 1 / 2 | 첫 토큰 p95 단축 · 반복 1 / 2 | 완료 p95 단축 · 반복 1 / 2 |
|---|---:|---:|---:|
| Granite 3.0 · 114688 | −0.17% / +0.36% | −6.18 / +2.85 ms | −6.40 / +12.48 ms |
| Granite 3.0 · 204800 | +0.28% / −0.37% | +8.00 / +0.18 ms | +2.58 / +2.41 ms |
| OLMoE · 114688 | +0.13% / +0.05% | −0.69 / −4.03 ms | +7.89 / +2.10 ms |
| OLMoE · 204800 | +0.91% / −2.28% | +11.06 / −56.61 ms | +31.74 / −137.47 ms |

처리량은 도착 대기까지 포함한 전체 재생 시간의 출력 토큰 수다. p95는 각 프로세스의 24개 요청에서 계산했다. Native 할당·예약 피크, 타이밍 구간 NVML 피크와 전체 프로세스 NVML 피크가 여덟 쌍에서 각각 같았다. OLMoE 114688만 두 반복에서 처리량이 모두 올랐으며 두 변화는 0.14%보다 작았다. 나머지 세 조건은 반복에 따라 처리량 변화 방향이 달랐다. [짝지은 결과](pairs.csv) · [배치와 피크](summary.csv) · [NVML 원본](nvml-samples.csv.gz) · [단계 경계](phases.csv)

시간 측정 16회에서 총 384개 요청의 호스트 토큰열이 저장된 원래 토큰열과 일치했다. 각 실행의 입장과 디코드 순서로 별도 재생해 요청의 첫 로짓과 이후 로짓·토큰, 최종 유효 KV를 검증했다. 모든 요청이 통과했다. [실행 원본](raw.csv.gz) · [상태](status.csv) · [동시 실행별 Nsight](../../router-selection/fused-serving/README.ko.md)

`c0cb094`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. [Azure 실행](../README.ko.md)의 오라클·도착 시각과 [GEMV 라이브러리](../../../head/prefetch/README.ko.md)를 사용한다. 두 경로에 `--decode-gemv-library LIBRARY --decode-attention-rows 2 --decode-vocabulary-rows 4`를 지정한다. 기준은 `--decode-router-selection batched`, 융합은 `--decode-router-selection fused --fused-selector-library SELECTOR.so`를 사용한다. [실험 코드](experiment.patch)
