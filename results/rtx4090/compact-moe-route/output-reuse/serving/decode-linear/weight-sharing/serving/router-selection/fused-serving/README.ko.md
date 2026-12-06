# 정확한 라우터 융합의 전체 모델 동시 실행

RTX 4090의 Granite 3.0·3.1과 OLMoE에서 [정확한 융합 선택기](../fused-exact/README.ko.md)를 프리필과 디코드가 겹치는 모델 Graph에 넣었다. QKV 투영 2행, 어휘 출력 4행, singleton 라우터 GEMV, 전문가 FC1·FC2와 병합, 프리필 Graph는 고정했다. 디코드의 각 층에서 동일한 FP16 라우터 점수를 기존 PyTorch 배치 선택이나 15·12단계 융합 선택에 전달했다. OLMoE는 디코드에 32 SM을 배정했고, Granite 두 모델은 전체 SM에서 실행했다.

| 모델 | B2의 두 번째 토큰 CPU 시간 단축 · 15단계 | 12단계 | 같은 PyTorch Graph A/A | Native 예약 피크 | 전체 프로세스 NVML 피크 |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 | 0.363 ms · 22/32 | 0.365 ms · 24/32 | 0.029 ms · 16/32 | 3,454 MiB | 4,330 MiB |
| Granite 3.1 | 1.154 ms · 18/32 | 2.040 ms · 19/32 | 1.434 ms · 20/32 | 7,574 MiB | 8,578 MiB |
| OLMoE | 2.353 ms · 18/32 | 1.930 ms · 19/32 | −0.603 ms · 14/32 | 15,186 MiB | 16,278 MiB |

시간은 두 입력·두 제출 순서에서 기준과 짝지은 차이의 중앙값과 빨라진 쌍 수다. Native 예약 피크와 예약 전 할당 피크는 각 모델의 네 Graph에서 같았다. 재생 중 최고 추가 할당은 모두 512 B였다. NVML은 같은 프로세스의 모든 경로를 합친 피크다. Granite 3.1의 전체 시간 차이는 A/A 차이와 겹쳤고 OLMoE에서 빨라진 쌍은 최대 19/32였다. Granite 3.0에서는 A/A보다 큰 약 0.36 ms 단축을 관측했다. 각 모델은 한 프로세스에서 한 번 실행했다. [타이밍 원본](waves.csv.gz) · [대응 지연](pairs.csv) · [요약](summary.csv) · [할당량](memory.csv) · [NVML 시계열](nvml-samples.csv.gz)

| 모델 | B2 선택 커널 시간 합 · PyTorch / 15단계 / 12단계 | B2 선택 커널 수 · PyTorch → 융합 | 전문가 병합 · PyTorch / 15단계 / 12단계 |
|---|---:|---:|---:|
| Granite 3.0 | 194 / 47 / 47 µs | 72 → 24 | 28 / 28 / 28 µs |
| Granite 3.1 | 303 / 67 / 68 µs | 96 → 32 | 55 / 45 / 45 µs |
| OLMoE | 166 / 41 / 39 µs | 48 → 16 | 38 / 41 / 38 µs |

Nsight Systems로 각 입력·제출 순서의 커널 시간을 더한 뒤 네 값의 중앙값을 구했다. 모든 모델에서 층마다 PyTorch top-k·정렬·softmax 세 호출이 융합 호출 하나로 줄었다. 전문가 병합은 같은 커널과 호출 수를 유지했다. Granite 3.1의 A/A 병합도 45 µs였다. OLMoE의 두 융합 경로에서는 겹쳐 실행한 전문가 투영 시간 합이 기준의 13.27 ms에서 15.15·15.54 ms로 늘었다. 각 커널 시간 합에는 다른 스트림과 동시에 실행한 구간이 포함된다. [프로파일 재생](profile.csv.gz) · [단계별 합](stages.csv.gz) · [디코드 단계 요약](profile-summary.csv) · [실제 커널 원본](kernels.csv.gz)

입력을 바꾼 A→B→A 검증에서 프리필과 두 디코드 스텝의 토큰, FP16 로짓, KV와 보호값 지문이 기준과 일치했다. 384회 타이밍 재생과 48회 별도 프로파일 재생에서 모두 기준 토큰을 확인했다. [실행 상태](status.csv)

`e14bbce`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. [GEMV 라이브러리](../../../head/prefetch/README.ko.md)와 [융합 선택 라이브러리](../fused-exact/README.ko.md)를 빌드한 뒤 [서빙 명령](../README.ko.md)에 `--gemv-paired router-fused --fused-selector-library LIBRARY --decode-gemv-rows 2 --decode-gemv-tile 8 --share-decode-logits split --blocks 8 --offsets 122880 192512`를 지정한다. Native 상한은 Granite 3.0 3,508 MiB, Granite 3.1 7,706 MiB, OLMoE 15,186 MiB를 사용한다. OLMoE에는 `--decode-sms 32`를 추가한다. 프로파일은 `--blocks 1 --nsight`로 재실행한다. [실험 코드](experiment.patch)
