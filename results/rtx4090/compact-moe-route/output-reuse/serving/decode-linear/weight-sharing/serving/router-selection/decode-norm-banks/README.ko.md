# Attention 입력과 어휘 투영에 정확한 정규화 배치 사용

[전문가 입력의 정확한 잔차·RMSNorm](../expert-entry-exact/README.ko.md)과 라우터 및 슬롯 전문가를 고정했다. 추가 경로에서는 같은 FP32 합산 순서의 커널이 각 요청의 원래 은닉 상태를 읽고 QKV 투영의 연속 입력을 직접 쓴다. 세 번째 경로는 마지막 어휘 투영 앞에도 적용한다. 기존 정규화와 같은 FP16 경계를 유지하며 원래 QKV·O와 어휘 투영 커널에 같은 배열 크기를 전달한다.

실제 디코드의 첫·중간·마지막 층의 attention 입력과 마지막 어휘 입력으로 폭 1·2·4·6·8을 검사했다. 두 WikiText 입력 A→B→A의 모델별 504행에서 FP32 역 RMS와 최종 FP16 활성값이 모두 일치했다. 전체 모델에서 입력 교체 후 프리필과 2개 디코드 스텝의 FP16 로짓·토큰·KV·보호값 지문도 같았다. 별도 타이밍 384회와 Nsight 48회에서 기준 토큰을 확인했다. [정확성과 마이크로 타이밍](micro.csv.gz) · [프로파일 원본](profile.csv.gz) · [실행 상태](status.csv)

| RTX 4090 동시 실행 | B2 CPU 단축 · attention 정규화 추가 | 어휘 정규화도 추가 | 동일 Graph A/A | 첫 토큰 CPU 단축 · attention만 추가 | Native 예약 피크 |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 | 3.462 ms · 27/32 | 3.569 ms · 21/32 | −0.051 ms | −0.425 ms | 3,454 MiB |
| Granite 3.1 | 4.285 ms · 27/32 | 5.138 ms · 22/32 | −0.429 ms | −1.706 ms | 7,574 MiB |
| OLMoE · 디코드 32 SM | 2.396 ms · 19/32 | 1.191 ms · 18/32 | −0.012 ms | −0.498 ms | 15,186 MiB |

지연 차이는 같은 입력·제출 순서의 쌍별 중앙값이다. 첫 토큰 열은 동시에 실행한 새 프리필 요청의 호스트 공개 시각이다. 어휘 앞까지 융합했을 때와 attention 앞까지만 융합했을 때를 직접 짝지으면 두 번째 토큰의 CPU 단축은 Granite 3.0 +0.127 ms, Granite 3.1 +0.823 ms, OLMoE −1.010 ms였다. 세 경로에서 native 예약·할당 피크와 재생의 추가 할당 512 B가 같았다. [대응 지연](pairs.csv) · [원본](waves.csv.gz) · [메모리](memory.csv) · [NVML 시계열](nvml-samples.csv.gz)

| 모델 | B2 attention 앞 정규화·입력 결합 · 기존 → 해당 구간 융합 | B2 어휘 앞 정규화·입력 결합 · 기존 → 해당 구간 융합 |
|---|---:|---:|
| Granite 3.0 | 1,913 → 68 µs | 78.6 → 2.9 µs |
| Granite 3.1 | 3,789 → 168 µs | 80.3 → 3.4 µs |
| OLMoE | 1,540 → 72 µs | 60.8 → 3.4 µs |

시간은 Nsight에서 산출한 해당 구간의 커널 시간 합의 네 경우 중앙값이다. Attention 앞의 레이어당 호출은 Granite의 65회와 OLMoE의 49회에서 각각 한 번으로 줄었다. 어휘 앞의 같은 감소는 두 디코드 스텝에서 각각 한 번 발생한다. 실제 어휘 투영과 전문가 병합 커널은 같은 코드로 실행됐다. [단계별 요약](profile-summary.csv) · [Granite 3.0 커널](kernels-granite_conversation.csv.gz) · [Granite 3.1 커널](kernels-granite31_toolagent.csv.gz) · [OLMoE 커널](kernels-toolagent.csv.gz)

`e14bbce`에서 패치를 적용한 뒤 패치 안의 CUDA 소스로 [정확한 전문가 입력 커널](../expert-entry-exact/README.ko.md)을 다시 빌드한다. 앞 비교의 모델별 상한에서 `--gemv-paired router-exact-norms --expert-entry-library LIBRARY`를 사용한다. 프로파일 집계에는 `--expert-entry --normalization-banks`를 추가한다. [재현 코드](experiment.patch)
