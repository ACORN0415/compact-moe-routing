# 정확한 FP16 RoPE와 Q·K 출력 저장소 재사용

기존 Granite 3.1 프리필의 낮은 예약 상한 실패는 attention의 RoPE 구간에 있었다. 한 Triton 커널에서 Q와 K 각각의 대응하는 두 원소를 모두 읽고, cos·sin에 의한 두 곱을 각각 FP16으로 반올림한 뒤 더한다. 별도 출력과 제자리 버전은 같은 커널을 호출한다. 제자리 버전의 Q·K는 서로 다른 투영이 소유하며, 두 값을 모두 읽은 후 그 두 위치에만 쓴다. 합성 입력뿐 아니라 실제 checkpoint eager 검증에서 각 레이어의 Q·K 값과 출력 stride를 PyTorch와 비교했고 모두 같았다. 최종 FP16 로짓, 토큰 및 유효 KV도 독립 기준과 일치했다. [정확성과 추가 할당의 원본](micro.csv) · [전체 모델 요약](summary.csv)

| 8,192토큰 · Granite 3.1 프리필의 두 전문가 정책 | 기존 RoPE · warp RMSNorm의 이전 피크 | 새 RoPE 별도 출력 | 새 RoPE 제자리 |
|---|---:|---:|---:|
| 누적 정규화 공간 · 7,042 MiB 상한 | 7,030 MiB | 6,994 MiB | 6,970 MiB |
| 누적 정규화 공간 · 7,010 MiB 상한 | 캡처 OOM | 6,994 MiB | 6,970 MiB |
| FC2 패널에서 정규화 복원 · 7,010 MiB 상한 | 캡처 OOM | 해당 조건 미측정 | 6,970 MiB |

실험은 2,048토큰 전문가 묶음과 expandable 12 MiB 할당기를 고정했다. 7,010 MiB의 누적 정규화 공간 일정에서 시간 중앙값은 새 별도 출력 252.06 ms, 새 제자리 255.93 ms였다. 두 방법의 실행 차이는 작았고 실제 예약 피크는 제자리 배치에서 24 MiB 낮았다. 같은 상한의 한 FP32 작업 텐서 RMSNorm과 제자리 RoPE 조합은 캡처에 실패했다. [전체 상한](status.csv) · [기존 RoPE 대조](../README.ko.md)

합성 8,192토큰의 Q24·K8, 헤드 폭 64 대조에서 원래 PyTorch는 추가 할당 72 MiB와 225.02 µs, 같은 연산의 별도 출력은 32 MiB와 36.87 µs, 입력 소유권을 넘기는 경로는 0 B와 35.86 µs였다. [합성 데이터 원본](micro.csv)

ExactLoop는 PyTorch와 비트 일치하는 융합 RoPE를 다뤘고, FlashInfer는 미리 계산한 cos·sin으로 Q/K를 제자리 회전한다. 여기서 검증한 범위는 지정한 FP16 Granite 프리필의 연산과 같은 커널의 저장소 배치가 실제 예약 상한에 미치는 영향이다. [ExactLoop §4.2](https://arxiv.org/html/2611.05150v1#S4.SS2) · [FlashInfer 제자리 RoPE](https://docs.flashinfer.ai/generated/flashinfer.rope.apply_rope_with_cos_sin_cache_inplace.html)

[이전 절차](../README.ko.md)와 동일하게 `bcfc29f`에 [실험 패치](experiment.patch)를 적용한다. 마이크로 대조는 `bench_exact_prefill_rope`다. 모델 실험은 `bench_retired_norm_model`에 `--rope distinct|inplace`를 추가한다. 정확성 검사는 실제 eager 레이어에서 수행한 다음 같은 연산의 CUDA Graph를 상한 아래에서 기록한다.

[낮은 상한과 SDPA를 고정한 Nsight 대조](boundary-and-profile/README.ko.md)를 추가했다.

[직접 K 기록 실험](direct-cache-append/README.ko.md)에서 Granite 3.1과 OLMoE의 K 복사 제거와 그 전체 프리필 효과를 대조했다.
