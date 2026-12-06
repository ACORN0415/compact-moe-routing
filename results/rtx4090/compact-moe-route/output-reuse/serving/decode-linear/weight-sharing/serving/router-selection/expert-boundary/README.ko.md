# 전문가 입력 잔차와 병합 출력 잔차의 독립 대조

RTX 4090의 FP16 Granite 3.0·3.1과 OLMoE에서 두 융합을 각각 켜고 끈 네 경로를 비교했다. 입력 쪽의 분리 경로는 PyTorch가 요청별 FP16 잔차를 같은 연속 목적지에 쓰고, [정확한 RMSNorm](../expert-entry-exact/README.ko.md)이 그 주소를 읽는다. 융합 경로는 기존 attention 출력에서 같은 잔차와 RMSNorm을 한 호출로 계산한다. 출력 쪽의 분리 경로는 기존 순서로 전문가 결과를 병합한 뒤 배율과 잔차를 배열 전체에 적용한다. 융합 경로는 같은 FP16 반올림을 병합 안에서 적용하고 잔차 목적지에 최종 상태를 직접 쓴다. QKV·O, 라우터, FC1 및 FC2 타일은 고정했다. 병합 후 잔차 융합에는 Megatron Core와 [프로젝트의 앞선 실험](../../../../../README.ko.md#kv-길이가-다른-요청의-전문가-배치)에 선례가 있다. [Megatron Core](https://docs.nvidia.com/megatron-core/developer-guide/0.20.0/apidocs/core/core.fusions.fused_moe_residual_add.html)

| 모델 | B2 병합·잔차 커널 합 · 분리 → 융합 | 호출 수 · 분리 → 융합 | B2 CPU 단축 · 입력 융합만 / 출력 융합만 | 같은 Graph A/A 절대 차이 중앙값 |
|---|---:|---:|---:|---:|
| Granite 3.0 | 78.88 → 29.73 µs | 72 → 24 | +0.653 / −0.059 ms | 1.652 ms |
| Granite 3.1 | 143.63 → 59.60 µs | 96 → 32 | +0.191 / +0.416 ms | 5.480 ms |
| OLMoE · 디코드 32 SM | 75.15 → 49.75 µs | 32 → 16 | −0.956 / +2.760 ms | 4.894 ms |

병합·잔차의 Nsight 비교는 입력 융합을 고정했다. 전체 B2 CPU 단축 열은 파형 시작부터 두 번째 토큰 공개까지의 시간을 입력·제출 순서 32쌍으로 비교했다. 입력 융합의 비교에서는 출력 잔차를 분리했고, 출력 융합의 비교에서는 입력 잔차를 융합했다. OLMoE의 전체 CPU 단축은 입력·제출 순서별로 −3.99~+3.17 ms였다. 커널 시간은 세 모델에서 34–62% 줄었고 전체 토큰 공개 시간에서 같은 방향의 개선은 확인되지 않았다. B2 GPU 시작 이벤트부터 완료까지의 구간만 비교한 출력 융합 효과는 입력 융합을 고정했을 때 +0.03·−0.83·+0.82 ms였다. [단계별 Nsight](profile-summary.csv) · [커널 원본](kernels.csv.gz) · [쌍별 시간](pairs.csv) · [입력과 제출 순서별 요약](strata.csv)

A→B→A에서 두 디코드 스텝과 프리필의 기준 FP16 로짓·토큰·KV·보호값 지문이 일치했다. 타이밍 480회와 별도 Nsight 60회에서 기준 토큰을 확인했다. 모델별 native 예약 피크는 각각 3,454·7,574·15,186 MiB로 같았고, 재생 시 추가 할당도 모두 512 B였다. 입력을 분리한 코드에서는 마지막 attention 행 참조가 전문가 호출까지 남아 있었다. 메모리는 경로들을 함께 캡처한 프로세스 피크로 해석한다. [메모리](memory.csv) · [NVML 시계열](nvml-samples.csv.gz) · [타이밍 원본](waves.csv.gz) · [상태](status.csv)

`e14bbce`에서 패치를 적용하고, 패치 내 `exact_expert_entry.cu`를 [앞선 정확한 정규화 대조](../decode-norm-banks/README.ko.md)와 같은 옵션으로 빌드한다. `--gemv-paired router-expert-boundary --expert-entry-library LIBRARY`를 사용한다. 프로파일 집계에는 `--expert-entry --expert-epilogue`를 지정한다. [재현 코드](experiment.patch)
