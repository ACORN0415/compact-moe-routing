# 회전한 K의 KV 캐시 직접 기록

고정 용량의 개인 KV 캐시에서 새 K에 RoPE를 적용할 때, 회전 커널이 projection의 원본을 읽고 살아 있는 접두부 바로 뒤의 K 저장소에 쓴다. Q는 이전처럼 제자리에서 회전한다. KV 갱신은 받은 K가 새 구간의 주소·형상·stride와 일치할 때 K 복사를 생략하고 V만 복사한다. 접두부 길이와 이후 보호 영역은 두 방식에서 같다. [실험 패치](experiment.patch)

| 체크포인트 · 캐시 입력 + 새 토큰 | K/V 복사 호출 · Nsight | 복사 커널 합계 | Graph 예약 피크 | 전체 프리필 쌍별 지연 단축 중앙값 |
|---|---:|---:|---:|---:|
| Granite 3.1 · 0 + 8,192 | 64→32 | 0.999→0.661 ms | 6,970 MiB | −1.44 ms · −0.57% · 1/4 |
| Granite 3.1 · 1,024 + 2,048 | 64→32 | 0.488→0.110 ms | 6,622 MiB | +1.09 ms · +1.34% · 4/4 |
| OLMoE · 512 + 2,048 | 32→16 | 0.430→0.331 ms | 13,788 MiB | −0.90 ms · −0.72% · 0/4 |

8,192토큰 조건은 7,042 MiB 상한을 적용했고, 캐시 접두부가 있는 조건의 상한은 별도로 설정하지 않았다. 두 경로의 할당 및 예약 피크는 모든 쌍에서 같았다. 두 입력과 AB/BA 독립 실행에서 복사 제거의 전체 프리필 효과는 체크포인트와 접두부에 따라 방향이 달랐다. 같은 방식의 독립 재캡처 변동은 이 실험에서 따로 추정하지 않았다. [실행 상태](status.csv) · [전체 프리필 쌍별 값](pairs.csv)

Nsight에서 빈 접두부의 Flash SDPA와 캐시 접두부가 있는 조건의 Cutlass 메모리 효율 SDPA는 방식별 커널 이름과 실행 geometry가 같았다. 캐시 접두부 조건에서 마스크 생성과 KV 헤드 확장에 쓰이는 별도 커널도 같은 구성이었다. 복사 커널 합계는 KV 추가 기록만 합쳤다. 프로파일은 독립 프로세스 한 번씩이며 전체 프리필 대조와 별도다. [프로파일 상태](status-profile.csv) · [Granite 8K](granite31-empty.kernel-summary.csv) · [캐시 Granite](granite31-cached.kernel-summary.csv) · [캐시 OLMoE](olmoe-cached.kernel-summary.csv)

실측 Graph는 새 입력 A→B→A에서 마지막 로짓·토큰, 모든 유효 K/V, 기존 접두부와 보호값을 검증했다. 직접 기록 모드의 레이어 검사는 Q의 비트와 stride, K의 비트를 다룬다. 직접 쓴 K는 캐시의 stride를 사용한다. 별도 감사 Graph는 전체 위치의 로짓·토큰과 동일한 KV 보호 조건을 측정 밖에서 재확인했다. 기준은 PyTorch RoPE와 프로젝트 FP16 전문가 조합이다. [전체 위치 감사](status-audit.csv)

`bcfc29f`에 실험 패치를 적용하고 `bench_retired_norm_model`을 사용한다. `--offsets 205824 268288 --cache-guard-tokens 4 --rope inplace|cache --prefix N`을 넘긴다. [RoPE 실험](../README.ko.md)의 정확한 warp RMSNorm, tiled route, 제자리 residual 합산 및 레이어별 scratch를 사용한다. 외부 예산 / 정규화 공간 예산 / 전문가 묶음은 Granite 8K에서 4.5 MiB / 16.5 MiB / 2048, 캐시 Granite에서 4.5 MiB / 4.5 MiB / 568, OLMoE에서 8.5 MiB / 8.5 MiB / 512다. 지연 대조는 `--samples 6 --replays 2`, 감사 Graph는 `--validate-all-logits`로 실행한다. [Nsight 집계](../boundary-and-profile/summarize_exact_prefill_rope.py)에 SQLite를 넘긴다.
