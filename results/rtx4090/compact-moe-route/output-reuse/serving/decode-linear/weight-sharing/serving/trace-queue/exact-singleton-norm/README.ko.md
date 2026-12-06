# Azure 재생에서 단일 요청 디코드의 정확한 RMSNorm

[정확한 다중 요청 전문가 입력](../exact-expert-entry/README.ko.md)을 두 경로에 고정했다. 추가 경로는 전체 모델을 한 요청씩 부르는 디코드에서 attention 앞·뒤와 어휘 투영 앞의 RMSNorm을 [동일한 singleton FP32 합산 순서의 CUDA 구현](../../router-selection/decode-norm-banks/README.ko.md)으로 바꾼다. 요청을 함께 디코드할 때는 이 변경을 끄고 기존 다중 요청 경로를 사용한다. 모델별 두 Azure 오프셋에서 독립 프로세스의 실행 순서를 뒤집어 한 번씩 반복했다.

| 모델 · 오프셋 | 처리량 변화 · 반복 1 / 2 | 첫 토큰 p95 단축 · 반복 1 / 2 | 완료 p95 단축 · 반복 1 / 2 |
|---|---:|---:|---:|
| Granite 3.0 · 114688 | +0.69% / +0.12% | +0.74 / −3.21 ms | +24.21 / +11.24 ms |
| Granite 3.0 · 204800 | +0.54% / −0.08% | −4.55 / −3.53 ms | +0.48 / −17.00 ms |
| OLMoE · 114688 | +0.23% / −0.05% | +5.24 / −6.85 ms | +9.49 / −1.78 ms |
| OLMoE · 204800 | +0.37% / −0.34% | +0.44 / −17.45 ms | +20.79 / −19.72 ms |

처리량은 도착 대기를 포함한다. 두 반복에서 Granite 114688의 증가폭은 0.7% 미만이었다. 다른 세 조건의 변화 방향은 반복에 따라 바뀌었다. Native 할당·예약 피크, 타이밍 구간과 전체 프로세스의 NVML 피크는 여덟 쌍 모두 같았다. [쌍별 성능](pairs.csv) · [조건과 피크](summary.csv) · [NVML 원본](nvml-samples.csv.gz)

전체 타이밍 16회의 호스트 토큰열과 각 라운드를 별도 재생한 384개 요청의 FP16 로짓·토큰·최종 KV는 보관한 기준에 일치했다. [검증 원본](raw.csv.gz) · [실행 상태](status.csv)

`c0cb094`에 패치를 적용한다. [앞선 정확한 RMSNorm의 Azure 대조](../exact-expert-entry/README.ko.md)의 설정을 두 경로에 사용하고, [추가 정규화 심볼이 있는 CUDA 라이브러리](../../router-selection/decode-norm-banks/README.ko.md)를 빌드한다. 실험 경로는 `--decode-exact-singleton-norms`를 추가한다. [실험 코드](experiment.patch)
