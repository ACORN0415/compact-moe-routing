# 디코드 잔차와 attention 출력의 제자리 재사용

기존 [정확한 디코드 RMSNorm](../expert-entry-exact/README.ko.md)의 입출력 주소를 바꿨다. 기준은 잔차와 정규화 활성값을 새 버퍼에 쓴다. 첫 실험 경로는 잔차를 해당 요청의 이전 상태에 덮고, 두 번째는 정규화 활성값도 O 투영 출력에 덮는다. 한 CTA가 자기 요청의 O 출력을 모두 읽은 다음 배리어 뒤에 새 값을 쓴다. 세 경로 모두 같은 FP16 산술, 라우터와 전문가 FC1·FC2를 실행하며 같은 순서의 병합 커널이 최종 상태를 잔차 버퍼에 직접 쓴다. 다음 층은 그 버퍼를 이어받는다. [실험 코드](experiment.patch)

실행 코드는 요청별 주소가 원래 행과 정확히 겹치는 경우만 허용한다. H와 O의 주소가 공유되거나 한 칸 밀리거나 행 순서가 바뀌면 거부한다. 세 모델의 폭을 본뜬 입력에서 27회 재생이 일치했고 잘못된 위치 12건을 거부했다. 전체 모델 A→B→A에서 기준의 FP16 로짓·토큰·KV·보호값 지문을 검증했다. 타이밍과 프로파일 432회, 경로 하나씩 캡처한 48회에서 기준 토큰이 같았다. [주소와 재생 검사](alias-check.csv) · [타이밍 원본](waves.csv.gz) · [프로파일 실행](profile.csv.gz) · [단일 경로 실행](single-capture.csv.gz)

| RTX 4090 동시 실행 | B2 CPU 단축 · 잔차만 / 두 버퍼 | 같은 Graph A/A | 단일 경로 native 예약 | 단일 경로 NVML · 기준 / 두 버퍼 |
|---|---:|---:|---:|---:|
| Granite 3.0 | +0.026 / +0.060 ms | −0.069 ms | 3,454 MiB | 4,292 / 4,292 MiB |
| Granite 3.1 | −0.258 / +0.808 ms | −4.295 ms | 7,574 MiB | 8,568 / 8,588 MiB |
| OLMoE | −3.893 / −0.009 ms | −0.098 ms | 15,186 MiB | 16,278 / 16,278 MiB |

시작 입력·제출 순서가 같은 32쌍의 중앙값이다. 두 버퍼 재사용이 빨랐던 쌍은 18·19·16개였다. 독립 프로세스의 캡처와 재생에서 native 할당·예약 피크는 경로마다 같았다. 층당 새 출력 두 행 뱅크를 생략하지만 전체 모델 peak에서는 절감이 관측되지 않았다. B2의 병합 시간 합은 기준·두 버퍼에서 29.3/29.2, 61.1/64.8, 41.1/50.1 µs였다. 커널 수는 각 모델에서 같았다. [짝지은 시간](pairs.csv) · [단일 캡처 메모리](single-capture-memory.csv) · [NVML 시계열](nvml-samples.csv.gz) · [단계별 Nsight](profile-summary.csv) · [커널 원본](kernels.csv.gz)

FlashInfer는 잔차와 정규화 출력을 제자리에서 업데이트하는 연산을 제공한다. vLLM OLMoE는 전문가 출력과 잔차를 다음 레이어의 RMSNorm에 넘겨 더한다. 여기서는 기존 FP16 순서로 병합한 직후 동일한 물리 잔차에 기록하는 경로에서 주소 재사용만 바꿨다. [FlashInfer](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html) · [vLLM OLMoE](https://docs.vllm.ai/en/v0.10.0/api/vllm/model_executor/models/olmoe.html)

`e14bbce`에 패치를 적용하고 [기존 융합 실험](../expert-entry-exact/README.ko.md)의 라이브러리와 모델별 입력·예산을 사용한다. `--gemv-paired router-entry-banks`로 비교한다. 독립 프로세스 메모리 대조에는 `--entry-bank-only fresh` 또는 `--entry-bank-only both`를 추가한다. [실행 상태](status.csv)
