# 제자리 RoPE의 하한 대조와 Nsight 검증

기존 2,048토큰 전문가 묶음과 expandable 12 MiB 할당기로 Granite 3.1의 8,192토큰 입력을 실행했다. 두 WikiText 오프셋 189440·251904를 사용했다. warp RMSNorm의 별도 RoPE 출력과 제자리 RoPE를 같은 커널에서 비교했다. [독립 상한 원본](status.csv) · [관측 피크와 시간](summary.csv)

| 상한 | warp · 별도 RoPE 출력 | warp · 제자리 RoPE | 128행 / 256행 PyTorch RMSNorm · 제자리 RoPE |
|---|---|---|---|
| 6,982 MiB | 캡처 실패 | 완료 · 6,970 MiB | 완료 · 6,972 MiB / 완료 · 6,970 MiB |
| 6,970 MiB | 캡처 실패 | 완료 · 6,970 MiB | 캡처 실패 / 완료 · 6,970 MiB |
| 6,958 MiB | 캡처 실패 | 캡처 실패 | 둘 다 캡처 실패 |

6,970 MiB에서 누적 정규화 공간을 사용하는 두 정확한 후보의 실측 예약 피크는 같았다. 256행 PyTorch와 warp의 지연 중앙값은 각각 285.46 ms와 255.05 ms였다. FC2 패널에서 정규화를 복원하는 일정의 warp·제자리 조합도 같은 상한을 통과했다. 모든 완료 실행의 실제 Q·K, stride와 마지막 로짓·토큰·KV는 기준과 일치했다.

별도의 8,192토큰 Nsight Systems 캡처는 같은 warp RMSNorm과 같은 전문가 일정을 유지했다. 세 경로의 Flash SDPA 커널 이름과 실행 geometry가 같았다. 원래 PyTorch, 별도 출력, 제자리 RoPE의 회전 커널 호출은 320→32→32회였고 시간 합계는 8.48→2.30→2.13 ms였다. 세 경우 모두 KV 쓰기용 복사 호출은 64회였다. 단계 시간의 절대값은 같은 두 입력 중 한 입력의 독립 프로파일이다. [Nsight 단계](profile-summary.csv) · [개별 커널](profile-kernels.csv.gz)

[같은 코드](../README.ko.md)에 `--offsets 189440 251904 --native-cap-mib MIB`를 넘겨 독립 상한을 재현한다. Nsight는 별도로 기존 오프셋 205824·268288, `--nsight --only prefix_2048 --samples 2 --replays 1`에서 실행했다. [집계 코드](summarize_exact_prefill_rope.py)에 세 SQLite를 넘겨 SDPA geometry와 회전 시간을 검증한다.
