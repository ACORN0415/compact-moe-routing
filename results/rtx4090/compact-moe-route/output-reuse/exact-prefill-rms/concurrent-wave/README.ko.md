# 정확한 프리필 정규화와 디코드 최적화의 동시 실행 대조

RTX 4090에서 실제 Granite 3.0·3.1, OLMoE FP16 체크포인트, 두 WikiText 입력과 기존 캐시 길이를 사용했다. 새 프리필과 기존 요청 묶음의 두 디코드 스텝을 겹쳤다. 프리필 RMSNorm·잔차 융합의 적용 여부와 디코드의 정확한 라우터·정규화 적용 여부를 독립적으로 바꿨다. 기준 CUDA Graph를 한 번 더 재생하는 대조도 넣었다. 프리필 경로를 바꾼 쌍은 실제로 같은 디코드 Graph 객체를 사용한다. 타이밍 480회와 Nsight 60회에서 프리필 및 두 디코드의 FP16 출력, 토큰, 유효 KV와 보호값이 프로젝트 기준과 일치했다. [타이밍 원본](waves.csv.gz) · [프로파일 원본](profile.csv.gz) · [쌍별 지연](pairs.csv)

| 모델 | 디코드를 최적화한 상태에서 프리필 정규화 추가 · 첫 토큰 단축 | 두 변경 적용 · 기준 대비 첫 토큰 단축 | 두 변경 적용 · 기준 대비 B2 완료 단축 | 실제 예약 피크 |
|---|---:|---:|---:|---:|
| Granite 3.0 | +1.14 ms · 29/32 | +0.36 ms · 26/32 | +8.00 ms · 32/32 | 3,454 MiB |
| Granite 3.1 | +2.15 ms · 18/32 | −3.61 ms · 8/32 | +8.71 ms · 29/32 | 7,596 MiB |
| OLMoE · 디코드 32 SM | +5.75 ms · 22/32 | −0.88 ms · 14/32 | +3.45 ms · 24/32 | 15,186 MiB |

입력, 제출 순서와 반복을 짝지어 지연 차이의 중앙값을 구했다. B2 완료는 공통 시작부터 기존 요청의 두 번째 토큰이 공개될 때까지의 누적 시간이다. 두 경로를 합친 설정에서 새 요청 첫 토큰과 기존 요청 완료가 함께 개선된 경우는 Granite 3.0이었다. 기준 Graph A/A의 첫 토큰 절대 차이 중앙값은 순서대로 0.15·3.07·4.94 ms, B2 완료에서는 2.22·6.83·6.09 ms였다. [전체 및 조건별 집계](summary.csv) · [메모리](memory.csv) · [NVML 시계열](nvml-samples.csv.gz)

Nsight에서 같은 최적화 디코드와 함께 실행된 프리필의 RMSNorm 커널 시간 합계는 Granite 3.0에서 1.44→0.32 ms, Granite 3.1에서 3.75→0.81 ms, OLMoE에서 1.40→0.43 ms였다. 두 입력과 두 제출 순서 각각의 시간 합을 중앙값으로 집계했다. 새 경로의 RMSNorm 시간에는 attention 뒤 잔차 융합도 포함된다. [정규화 시계열 집계](profile-norms.csv) · [전체 단계](profile-stages.csv.gz)

OLMoE에서 두 프리필 Graph를 순서대로 준비하면 두 번째 경로를 예열하는 동안 각각 15,186 MiB와 15,218 MiB 상한에서 실패했다. 각 프리필 Graph를 별도 프로세스에 준비하면 두 경로 모두 15,186 MiB를 통과했다. 최종 대조는 같은 스트림에서 두 프리필 변형을 먼저 예열하고 임시 참조를 해제한 뒤 동일 풀로 캡처해 15,186 MiB에서 완료했다. 디코드 Graph는 다른 풀에 둔다. [초기 상태](status.csv) · [독립 Graph와 합동 캡처 재시도](status-retry.csv) · [예열 후 캡처](status-share.csv)

`e14bbce`에 [실험 패치](experiment.patch)를 적용하고 CUDA 프리필·디코드 라이브러리를 같은 옵션으로 빌드한다. `bench_private_tail_wave --gemv-paired prefill-exact-norm --prefill-norm-library LIBRARY --offsets 143360 211968 --blocks 8`을 사용했다. OLMoE에는 `--decode-sms 32 --prefill-warm-separately`를 추가했다. 프로파일은 `--blocks 1 --nsight`, SQLite 집계는 `--expert-entry --normalization-banks --prefill-normalization`으로 실행한다.
