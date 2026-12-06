# 동시 서빙에서 정확한 라우터와 정규화의 조합

RTX 4090에서 새 프리필 요청 하나와 기존 요청 묶음의 두 디코드 스텝을 겹쳤다. 같은 FP16 체크포인트, 입력, 메모리 상한, attention·어휘·전문가 투영, 병합을 유지했다. Granite 3.0·3.1에서는 기존 요청 8개, OLMoE에서는 6개와 디코드 전용 32 SM을 사용했다. 각 입력과 제출 순서에서 PyTorch 배치 선택, 그 동일 Graph 재생, 정확한 라우터 선택을 순차적으로 추가한 세 경로를 교차 재생했다. 첫 추가 경로는 선택만, 다음은 전문가 입력의 잔차·정규화, 마지막은 attention 입력의 정규화까지 바꾼다. 각 경로의 같은 프리필과 두 디코드 스텝에서 확인한 FP16 로짓·토큰·KV·보호값 지문은 타이밍 480회와 별도 Nsight 60회에서 일치했다. [원본 실행](waves.csv.gz) · [프로파일 실행](profile.csv.gz) · [실행 상태](status.csv)

| 모델 | 선택만 바꾼 B2 CPU 단축 | 세 변경을 합친 B2 CPU 단축 | B2 GPU 구간 단축 | 동시 프리필 첫 토큰 CPU 단축 | Native 예약 피크 |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 | +0.28 ms · 19/32 | +7.65 ms · 30/32 | +3.92 ms · 28/32 | −0.91 ms · 5/32 | 3,454 MiB |
| Granite 3.1 | +0.73 ms · 19/32 | +9.98 ms · 29/32 | −0.51 ms · 13/32 | −4.63 ms · 9/32 | 7,574 MiB |
| OLMoE | −0.58 ms · 14/32 | +5.74 ms · 22/32 | +0.43 ms · 19/32 | −1.20 ms · 14/32 | 15,186 MiB |

각 수치는 PyTorch 배치 선택 기준 쌍별 차이 중앙값과 단축된 쌍 수다. B2 CPU는 공통 시작부터 두 번째 토큰 공개까지 누적 시간이다. B2 GPU 구간은 B2 시작 이벤트부터 끝 이벤트까지의 시간이다. 동일 Graph 두 재생의 B2 CPU 절대 쌍별 차이 중앙값은 모델 순서대로 1.41, 6.69, 4.75 ms였다. B2 GPU 구간의 해당 값은 0.41, 3.58, 3.81 ms였다. Granite 3.0의 B2 구간 단축은 A/A 변동보다 컸다. Granite 3.1과 OLMoE의 누적 단축에는 B2 이전 구간과 실행 중첩의 변화가 포함된다. 동일 상한에서 모든 경로의 native 예약·할당 피크와 재생 추가 할당 512 B가 같았다. NVML 파일은 경로를 섞은 프로세스의 시계열이다. [쌍별 원본](pairs.csv) · [입력과 제출 순서별 요약](strata.csv) · [메모리](memory.csv) · [NVML 시계열](nvml-samples.csv.gz)

| 모델 | B2 선택 · 기준 → 전체 조합 | B2 전문가 입력 잔차·정규화 | B2 attention 앞 정규화·입력 결합 |
|---|---:|---:|---:|
| Granite 3.0 | 194 → 48 µs | 2,326 → 70 µs | 1,917 → 68 µs |
| Granite 3.1 | 290 → 87 µs | 3,565 → 178 µs | 2,910 → 169 µs |
| OLMoE | 167 → 43 µs | 1,553 → 84 µs | 1,366 → 72 µs |

커널 시간은 Nsight에서 단계 내부의 해당 시간 합을 계산한 뒤 두 입력과 두 제출 순서의 중앙값을 낸 것이다. PyTorch 배치 선택의 top-k·정렬·softmax 세 호출을 층당 한 호출로 바꿨다. 전문가 투영은 층당 두 호출, 병합은 층당 한 호출이었다. [단계별 요약](profile-summary.csv) · [단계별 원본](stages.csv.gz) · [Granite 3.0 커널](kernels-granite_conversation.csv.gz) · [Granite 3.1 커널](kernels-granite31_toolagent.csv.gz) · [OLMoE 커널](kernels-toolagent.csv.gz)

`e14bbce`에서 [실험 패치](experiment.patch)를 적용한다. [정확한 라우터 선택](../README.ko.md)과 [정확한 정규화](../decode-norm-banks/README.ko.md)의 CUDA 라이브러리를 사용한다. 이전 모델별 상한 3,508·7,706·15,186 MiB에서 `--gemv-paired router-composed --offsets 122880 192512 --blocks 8`로 실행한다. 프로파일은 `--blocks 1 --nsight`로 기록하고 `--expert-entry --normalization-banks`로 집계한다.
